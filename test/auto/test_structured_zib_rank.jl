using ForwardDiff, GLLVModels, LinearAlgebra, Logging, Test

@testset "Structured ZIB signed cell derivatives" begin
    G = GLLVModels
    d1 = ForwardDiff.derivative
    function mass(y, n, eta, logit)
        p, pi = inv(1 + exp(-eta)), inv(1 + exp(-logit))
        binomial = binomial_coefficient(y, n) * p^y * (1 - p)^(n-y)
        return log((1 - pi) * binomial + (iszero(y) ? pi : 0))
    end
    binomial_coefficient(y, n) = binomial(n, y)
    negative = 0
    for n in (1, 12), y in (0, min(n, 3), n), eta in (-2.1, -0.5, 1.2), logit in (-1.3, 0.25)
        u(e, a) = d1(x -> mass(y, n, x, a), e)
        w(e, a) = -d1(x -> u(x, a), e)
        point = G._zib_rank_cell(y, eta, logit, n)
        @test point.logmass ≈ mass(y, n, eta, logit) atol=1e-12
        @test point.score ≈ u(eta, logit) atol=1e-12
        @test point.weight ≈ w(eta, logit) atol=1e-12
        @test point.weight_eta ≈ d1(x -> w(x, logit), eta) atol=1e-11
        @test point.density_logit ≈ d1(x -> mass(y, n, eta, x), logit) atol=1e-12
        @test point.score_logit ≈ d1(x -> u(eta, x), logit) atol=1e-12
        @test point.weight_logit ≈ d1(x -> w(eta, x), logit) atol=1e-12
        negative += point.weight < 0
    end
    @test negative > 0
    @test G._zib_rank_cell(0, 800.0, 0.0, 12).logmass ≈ -log(2)
    @test G._zib_rank_cell(12, 800.0, 0.0, 12).logmass ≈ -log(2)
    @test G._zib_rank_cell(0, -800.0, 0.0, 12).logmass == 0
    @test G._zib_rank_cell(12, -800.0, 0.0, 12).logmass ≈ -9600 - log(2)
end

@testset "Structured ZIB frozen joint likelihood and adjoint" begin
    G = GLLVModels
    Y = [0 1 3 0 2 0 4 2 1 0 0 4 2 0 2 1 2 4;
         1 0 5 2 5 3 0 0 6 4 1 0 0 4 3 2 0 2;
         1 0 0 2 4 1 0 3 1 0 1 0 2 5 0 0 3 0]
    p, n = size(Y)
    N = [12 + mod(i + j, 4) for i in 1:p, j in 1:n]
    N[1, 1] = 1
    groups = repeat(1:6; inner=3)
    K = [0.48^abs(i-j) for i in 1:6, j in 1:6] + 1e-8I
    sources = [SourceCovariance(K; groups, name=:phy, rank=1, unique=true),
               SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name=:tip, rank=1, unique=true)]
    design = G._trait_mean_design(p, n)
    raw = [s.projection * s.covariance * s.projection' for s in sources]
    y = vec(Float64.(Y))
    family = zi_binomial()
    logit(x) = log(x / (1 - x))
    beta = logit.([0.18, 0.27, 0.20])
    alpha = logit.([0.23, 0.35, 0.48])
    fixed = (((phy=0, tip=0), -92.9629305049704, 1.0804140707088088),
             ((phy=1, tip=0), -94.1623420053345, 1.1011180830420382),
             ((phy=0, tip=1), -94.2939826952697, 1.0952687231143035),
             ((phy=1, tip=1), -95.3249695030512, 1.1720496142592387))
    for (ranks, expected, min_precision) in fixed
        candidates = G._structured_candidate_sources(sources, ranks)
        projected, lift = G._rank_source_span(candidates, raw, p)
        factors = G._rank_kernel_factors(candidates, lift, p)
        phy = iszero(ranks.phy) ? Float64[] : [0.38, -0.28, 0.31]
        tip = iszero(ranks.tip) ? Float64[] : [0.31, 0.39, -0.34]
        theta = vcat(beta, phy, log.([0.22, 0.27, 0.18]), tip, log.([0.23, 0.21, 0.26]), alpha)
        trials = vec(N)
        normalizers = G._zi_rank_normalizers(y, trials)
        point = G._zip_rank_point(theta, y, design, candidates, p, normalizers;
                                  lift, kernel_factors=factors, family, trials)
        @test point.message === nothing
        @test point.value ≈ expected atol=1e-8 rtol=0
        @test point.minimum ≈ min_precision atol=1e-7 rtol=0
        @test length(theta) == G._zip_rank_nparams(family, candidates, p) == 12 + 3sum(values(ranks))
        blocks = G._zib_rank_independent_blocks(candidates, p)
        @test length(blocks) == (ranks == (phy=0, tip=0) ? p : 1)
        @test sum(G._zib_rank_block_logmasses(point, blocks)) ≈ point.value atol=1e-9 rtol=0
        if ranks == (phy=1, tip=0)
            fg(v, gradient=nothing) = G._zip_rank_fg!(true, gradient, v, y, design, projected, candidates, p;
                                                      lift, kernel_factors=factors, family, trials)
            gradient = similar(theta)
            @test fg(theta, gradient) ≈ -expected atol=1e-8 rtol=0
            native = [-1.8535066994910521, -3.9581619056834354, -2.5708504133928334,
                      -0.039085999259497024, -0.55520651397977872, -1.2503294536666532]
            @test -[gradient[1:p]; gradient[end-p+1:end]] ≈ native atol=1e-7 rtol=0
            for j in eachindex(theta)
                step = zeros(length(theta))
                step[j] = 1e-5
                @test gradient[j] ≈ (fg(theta + step) - fg(theta - step)) / 2e-5 atol=1e-6 rtol=1e-6
            end
            changed = copy(N)
            changed[2, 6] += 6
            changed_trials = vec(changed)
            altered = G._zip_rank_point(theta, y, design, candidates, p, G._zi_rank_normalizers(y, changed_trials);
                                        lift, kernel_factors=factors, family, trials=changed_trials)
            @test altered.value ≈ -94.6490677485194 atol=1e-8 rtol=0
        end
    end
end

@testset "Structured ZIB positive independent block mass" begin
    G = GLLVModels
    beta = fill(-0.77471988177546347, 2)
    alpha = zeros(2)
    variance = 3.9335369928719941
    for link in (0.0, 0.2, 1e-30)
        kernel = [1.0 link; link 1.0]
        source = SourceCovariance(kernel; groups=[1, 2], name=:phy, mode=:indep)
        point = G._zip_rank_loading_value([0, 4], Matrix(cholesky(Symmetric(variance .* kernel)).L),
                                          beta, alpha; trials=[12, 15])
        @test point.message === nothing
        blocks = G._zib_rank_independent_blocks([source], 1)
        logmasses = G._zib_rank_block_logmasses(point, blocks)
        @test sum(logmasses) ≈ point.value atol=1e-10 rtol=0
        if iszero(link)
            @test blocks == [[1], [2]]
            @test point.minimum ≈ 0.12 atol=1e-9
            @test point.value ≈ -3.06201255472301 atol=1e-9
            @test first(logmasses) ≈ 0.385924541054208 atol=1e-9
            @test occursin("independent block", G._zib_rank_block_diagnostic(logmasses))
        else
            @test blocks == [[1, 2]]
            @test G._zib_rank_block_diagnostic(logmasses) === nothing
        end
    end
    # Separate the trait blocks when neither source introduces trait covariance.
    independent = SourceCovariance(Matrix{Float64}(I, 2, 2); groups=[1, 1, 2], mode=:indep)
    @test G._zib_rank_independent_blocks([independent], 2) == [[1, 3], [2, 4], [5], [6]]
    # Opposite signs in two sources do not certify independence.
    sources = [SourceCovariance([1.0 r; r 1.0]; groups=[1, 2], mode=:indep) for r in (0.2, -0.2)]
    @test G._zib_rank_independent_blocks(sources, 1) == [[1, 2]]
end

@testset "Structured ZIB admission and selected fit" begin
    G = GLLVModels
    groups = repeat(1:6; inner=6)
    Y = [0 1 2 2 3 2 0 2 3 4 3 3 0 4 5 5 4 5 0 2 2 3 2 3 0 4 5 6 4 5 0 6 7 7 8 7]
    N = reshape([12 + mod(j, 4) for j in eachindex(Y)], size(Y))
    N[1, 1] = 1
    sources = [SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name=:tip, mode=:indep)]
    options = (; ranks=(tip=[0],), family=zi_binomial(), site_groups=groups)
    @test G._zip_rank_validate(Y; family=options.family, trials=12) == fill(12, size(Y))
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:aic)
    @test_throws DimensionMismatch select_lv(Y, sources; options..., criterion=:aic, N=N')
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:aic, N=vec(N))
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:aic, N=12.5)
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:aic, N=0)
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:aic, N, sigma_eps_fixed=0.3)
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:aic, N, X=ones(length(Y), 1))
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:aic, N, mask=(Y .> 0))
    @test_throws ArgumentError select_lv(max.(Y, 1), sources; options..., criterion=:aic, N)
    @test_throws ArgumentError select_lv(zero(Y), sources; options..., criterion=:aic, N)
    failure = try
        G._zip_rank_validate([0 1 0 1; 0 3 1 2]; family=options.family, trials=[1 1 1 1; 2 5 3 4])
    catch err
        err
    end
    @test failure isa ArgumentError && occursin("single-trial", sprint(showerror, failure))

    selection = select_lv(Y, sources; options..., criterion=:bic_sites, N)
    @test selection.complete
    best = only(selection.attempts)
    @test best.status === :ok
    @test best.nobs == length(Y)
    @test best.npar == 3
    @test best.bic_sites ≈ -2best.loglik + log(6) * 3
    @test sum(best.fit.block_logmasses) ≈ best.loglik atol=1e-9 rtol=0
    fit = with_logger(NullLogger()) do
        fit_gllvm(Y, sources; options..., criterion=:aic, N)
    end
    @test fit isa G.ZIBRankSourcesFit
    @test fit.family === :zi_binomial
    @test fit.trials == N
    @test fit.trials !== N
end

@testset "Structured ZIB blocked CV uses training trial counts" begin
    G = GLLVModels
    family = zi_binomial()
    groups = repeat(1:6; inner=6)
    folds = 1 .+ iseven.(groups)
    training = findall(==(1), folds)
    Y = [0 1 2 2 3 2 0 2 3 4 3 3 0 4 5 5 4 5 0 2 2 3 2 3 0 4 5 6 4 5 0 6 7 7 8 7]
    N = reshape([12 + mod(j, 4) for j in eachindex(Y)], size(Y))
    N[1, 1] = 1
    changed = copy(N)
    changed[1, findfirst(==(2), folds)] += 6
    sources = [SourceCovariance([0.45^abs(i-j) for i in 1:6, j in 1:6];
                                groups, name=:phy, mode=:indep)]
    fitted = G.ZIBRankSourcesFit[]
    function train(data, candidates, trials)
        @test data == Y[:, training]
        @test trials == N[:, training]
        @test only(candidates).projection == only(sources).projection[training, :]
        fit = G._fit_zip_rank_sources(data, candidates; g_tol=1e-6, iterations=500, optimizer=nothing,
                                       family, trials)
        push!(fitted, fit)
        return fit
    end
    base = G._structured_zip_cv_score(Y, training, sources, train; family, trials=N)
    perturbed = G._structured_zip_cv_score(Y, training, sources, train; family, trials=changed)
    @test isfinite(base) && isfinite(perturbed) && max(base, perturbed) <= 0
    @test abs(base - perturbed) > 1e-6
    @test fitted[1].parameters == fitted[2].parameters
    @test fitted[1].loglik == fitted[2].loglik
    @test fitted[1].mode_gradient == fitted[2].mode_gradient
    @test fitted[1].trials == fitted[2].trials == N[:, training]

    options = (; family, ranks=(phy=[0],), criterion=:blocked_cv, site_groups=groups, folds)
    selected = select_lv(Y, sources; options..., N)
    @test selected.complete
    @test selected.refit_message === nothing
    @test selected.best.blocked_cv ≈ -sum(row -> row.log_score, selected.best.folds)
    @test only(filter(row -> row.fold == 2, selected.best.folds)).log_score ≈ base atol=1e-7 rtol=0
    @test selected.best.fit.trials == N
    @test selected.best.fit.trials !== N
    shortcut = with_logger(NullLogger()) do
        fit_gllvm(Y, sources; options..., N=changed)
    end
    @test shortcut isa G.ZIBRankSourcesFit
    @test shortcut.trials == changed
    @test shortcut.trials !== changed

    @test_throws ArgumentError select_lv(Y, sources; family, ranks=(phy=[0],), criterion=:blocked_cv, N, folds)
    split = copy(folds)
    split[1] = 2
    @test_throws r"belongs to more than one fold" select_lv(Y, sources; merge(options, (; folds=split))..., N)
    @test_throws DimensionMismatch select_lv(Y, sources; options..., N=N')
    invalid = copy(N)
    invalid[1, end] = Y[1, end] - 1
    @test_throws r"successes must satisfy" select_lv(Y, sources; options..., N=invalid)

    # Only trait 2 loses all multi-trial observations when fold 1 is held out.
    two_traits = vcat(Y, Y)
    two_traits[2, folds .== 2] .= min.(two_traits[2, folds .== 2], 1)
    few_trials = vcat(N, N)
    few_trials[2, folds .== 2] .= 1
    @test G._zip_rank_validate(two_traits; family, trials=few_trials) == few_trials
    incomplete = select_lv(two_traits, sources; options..., N=few_trials)
    @test !incomplete.complete
    @test incomplete.best === nothing
    failed = only(filter(row -> row.fold == 1, only(incomplete.attempts).folds))
    @test ismissing(failed.log_score)
    @test occursin("Trait(s) 2 have no observation with trials >= 2", failed.message)
    eligible = only(filter(row -> row.fold == 2, only(incomplete.attempts).folds))
    @test eligible.log_score isa Float64 && eligible.log_score <= 0
    @test eligible.message === nothing
end

@testset "Structured ZIB blocked CV rejects positive log masses and scores" begin
    G = GLLVModels
    family = zi_binomial()
    Y = [0 4 0]
    N = [12 15 12]
    training = [1, 2]
    beta = -0.77471988177546347
    variance = 3.9335369928719941
    theta = [beta, 0.0, 0.0]
    function fixed(data, train_sources, trials)
        point = G._zip_rank_cv_point(data, train_sources, theta; family, trials)
        @test point.message === nothing
        return G.ZIBRankSourcesFit([beta], [0.0], [0.5], [ones(1, 1)], theta,
            point.value, length(data), true, 0.0, point.mode_gradient, point.minimum,
            0, NamedTuple[], :zi_binomial, trials, point.block_logmasses)
    end
    isolated = [SourceCovariance(reshape([variance], 1, 1); groups=[1], name=:phy, mode=:indep)]
    positive = G._zip_rank_cv_point([0;;], isolated, theta; family, trials=[12;;])
    @test positive.raw_value ≈ 0.385924541054208 atol=1e-9 rtol=0
    @test occursin("joint Laplace log mass is positive", positive.message)

    for link in (0.0, 1e-30)
        sources = [SourceCovariance([0.24 link; link variance]; groups=[1, 1, 2], name=:phy, mode=:indep)]
        joint = G._zip_rank_cv_point(Y, sources, theta; family, trials=N)
        @test joint.minimum ≈ 0.12 atol=1e-9 rtol=0
        @test joint.raw_value < 0
        if iszero(link)
            @test occursin("independent block Laplace log mass is positive", joint.message)
            @test_throws r"independent block Laplace log mass is positive" G._structured_zip_cv_score(
                Y, training, sources, fixed; family, trials=N)
        else
            @test joint.message === nothing
            @test joint.block_logmasses == [joint.value]
            @test_throws r"ZIB held log probability must be finite and nonpositive" G._structured_zip_cv_score(
                Y, training, sources, fixed; family, trials=N)
        end
    end
end

@testset "Measured ZIB preserves pairing, fold totals, and training estimates" begin
    G = GLLVModels
    family = zi_binomial()
    groups = repeat(1:6; inner=6)
    folds = 1 .+ iseven.(groups)
    Y = [0 1 2 2 3 2 0 2 3 4 3 3 0 4 5 5 4 5 0 2 2 3 2 3 0 4 5 6 4 5 0 6 7 7 8 7]
    N = reshape([12 + mod(j, 4) for j in eachindex(Y)], size(Y))
    mask = trues(size(Y))
    mask[1, [4, 19, 35]] .= false
    excluded_Y, excluded_N = copy(Y), copy(N)
    excluded_Y[.!mask] .= -9
    excluded_N[.!mask] .= -8
    missing_Y, missing_N = Matrix{Union{Missing,Int}}(Y), Matrix{Union{Missing,Int}}(N)
    missing_Y[1, 4] = missing
    missing_N[1, [19, 35]] .= missing
    recorded = Matrix{Union{Missing,Int}}(N)
    recorded[.!mask] .= missing
    K = [0.45^abs(i-j) for i in 1:6, j in 1:6]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep)]
    options = (; family, ranks=(phy=[0],), site_groups=groups)

    explicit = select_lv(excluded_Y, sources; options..., criterion=:bic_sites, N=excluded_N, mask)
    inferred = select_lv(missing_Y, sources; options..., criterion=:bic, N=missing_N)
    @test explicit.complete && inferred.complete
    @test explicit.observation_mask == inferred.observation_mask == mask
    @test explicit.observed_trials == inferred.observed_trials == sum(N[mask])
    @test explicit.observed_successes == inferred.observed_successes == sum(Y[mask])
    @test explicit.best.fit.parameters == inferred.best.fit.parameters
    @test isequal(explicit.best.fit.trials, recorded)
    @test isequal(inferred.best.fit.trials, recorded)
    @test explicit.best.nobs == count(mask) && explicit.best.npar == 3
    @test explicit.best.bic ≈ -2explicit.best.loglik + log(count(mask)) * 3
    @test explicit.best.bic_sites ≈ -2explicit.best.loglik + log(6) * 3
    @test sum(explicit.best.fit.block_logmasses) ≈ explicit.best.loglik atol=1e-9 rtol=0
    @test_throws r"missing trial count as observed" select_lv(Y, sources; options...,
        criterion=:bic, N=missing_N, mask=trues(size(Y)))
    @test_throws r"positive integers" select_lv(Y, sources; options..., criterion=:bic,
        N=excluded_N, mask=trues(size(Y)))
    @test_throws r"successes must satisfy" select_lv(Y, sources; options..., criterion=:bic,
        N=1, mask)

    cv_options = (; options..., criterion=:blocked_cv, folds)
    cv = select_lv(excluded_Y, sources; cv_options..., N=excluded_N, mask)
    @test cv.complete && cv.best.fit.parameters == explicit.best.fit.parameters
    @test cv.best.blocked_cv ≈ -sum(f -> f.log_score, cv.best.folds)
    for row in cv.best.folds
        held = mask .& reshape(folds .== row.fold, 1, :)
        train = mask .& .!held
        @test row.n_train == count(train) && row.n_held == count(held)
        @test row.trials_train == sum(N[train]) && row.trials_held == sum(N[held])
        @test row.successes_train == sum(Y[train]) && row.successes_held == sum(Y[held])
    end
    shortcut = with_logger(NullLogger()) do
        fit_gllvm(missing_Y, sources; cv_options..., N=missing_N)
    end
    @test shortcut.parameters == cv.best.fit.parameters
    @test isequal(shortcut.trials, recorded)

    training = findall(==(1), folds)
    changed = copy(excluded_N)
    held_positive = findfirst(mask .& reshape(folds .== 2, 1, :) .& (Y .> 0))
    changed[held_positive] += 6
    function train(data, candidates, trials, training_mask)
        @test data == excluded_Y[:, training] && training_mask == mask[:, training]
        @test trials == excluded_N[:, training]
        return G._fit_zip_rank_sources(data, candidates; family, trials, mask=training_mask,
                                        g_tol=1e-6, iterations=500, optimizer=nothing)
    end
    base = G._structured_zip_cv_point(excluded_Y, training, sources, train; family, trials=excluded_N, mask)
    perturbed = G._structured_zip_cv_point(excluded_Y, training, sources, train; family, trials=changed, mask)
    @test base.fit.parameters == perturbed.fit.parameters
    @test isequal(base.fit.trials, perturbed.fit.trials)
    @test base.train.value == perturbed.train.value
    @test base.held_score == only(filter(f -> f.fold == 2, cv.best.folds)).log_score
    @test perturbed.held_score <= 0 && abs(base.held_score - perturbed.held_score) > 1e-6

    few_trials, few_successes = copy(N), copy(Y)
    few_trials[:, folds .== 2] .= 1
    few_successes[:, folds .== 2] .= min.(few_successes[:, folds .== 2], 1)
    failed = select_lv(few_successes, sources; cv_options..., N=few_trials, mask, iterations=0)
    fold = first(only(failed.attempts).folds)
    @test !failed.complete && failed.best === nothing && ismissing(fold.log_score)
    @test occursin("no observation with trials >= 2", fold.message)
    @test fold.trials_train == fold.n_train == count(mask[:, folds .== 2])
    @test with_logger(NullLogger()) do
        fit_gllvm(few_successes, sources; cv_options..., N=few_trials, mask, iterations=0) === nothing
    end
end

@testset "Measured ZIB checks independent blocks on observed covariance support" begin
    G = GLLVModels
    family = zi_binomial()
    Y = [0 4 -9 0]
    mask = Y .>= 0
    trials = [12 15 -8 12]
    observed = G._zip_rank_observed(Y, mask; family, trials)
    theta = [-0.77471988177546347, 0.0, 0.0]
    variance = 3.9335369928719941
    for link in (0.0, 1e-30)
        K = [0.24 0.1 link; 0.1 1.0 0.1; link 0.1 variance]
        sources = [SourceCovariance(K; groups=[1, 1, 2, 3], mode=:indep)]
        @test G._zib_rank_independent_blocks(sources, 1) == [[1, 2, 3, 4]]
        point = G._zip_rank_cv_point(Y, sources, theta; family, mask, trials)
        @test point.raw_value < 0
        if iszero(link)
            @test G._zib_rank_independent_blocks(sources, 1; observed) == [[1, 2], [3]]
            @test occursin("independent block Laplace log mass is positive", point.message)
        else
            @test G._zib_rank_independent_blocks(sources, 1; observed) == [[1, 2, 3]]
            @test point.message === nothing
            @test point.block_logmasses == [point.value]
        end
    end

    # A supported latent edge still joins two measured cells from different
    # traits when those traits are measured in disjoint units.
    Y_cross = [0 -9; -9 4]
    cross = G._zip_rank_observed(Y_cross, Y_cross .>= 0; family, trials=12,
                                 require_both_outcomes=false)
    K_cross = [1.0 0.2; 0.2 1.0]
    independent = SourceCovariance(K_cross; groups=1:2, mode=:indep)
    latent = SourceCovariance(K_cross; groups=1:2, mode=:latent, rank=1, unique=true)
    @test G._zib_rank_independent_blocks([independent], 2; observed=cross) == [[1], [2]]
    @test G._zib_rank_independent_blocks([latent], 2; observed=cross) == [[1, 2]]
end
