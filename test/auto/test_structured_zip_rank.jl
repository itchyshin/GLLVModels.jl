using ForwardDiff, GLLVModels, LinearAlgebra, Logging, Test

@testset "Structured zero-inflated Poisson observed cell derivatives" begin
    G = GLLVModels
    function density(y, eta, logit)
        pi = inv(1 + exp(-logit))
        m = exp(eta)
        y == 0 && return log(pi + (1 - pi) * exp(-m))
        return log1p(-pi) + y*eta - m - sum(log, 1:y)
    end
    derivative = ForwardDiff.derivative
    negative = 0
    for y in (0, 1, 5), eta in (-2.1, 0.0, 1.2, 2.1), logit in (-1.3, 0.25)
        dmean(e, l) = derivative(x -> density(y, x, l), e)
        w(e, l) = -derivative(x -> dmean(x, l), e)
        point = G._zip_rank_cell(y, eta, logit)
        @test point.logmass ≈ density(y, eta, logit) atol=1e-12
        @test point.score ≈ dmean(eta, logit) atol=1e-12
        @test point.weight ≈ w(eta, logit) atol=1e-12
        @test point.weight_eta ≈ derivative(x -> w(x, logit), eta) atol=1e-11
        @test point.density_logit ≈ derivative(x -> density(y, eta, x), logit) atol=1e-12
        @test point.score_logit ≈ derivative(x -> dmean(eta, x), logit) atol=1e-12
        @test point.weight_logit ≈ derivative(x -> w(eta, x), logit) atol=1e-12
        negative += point.weight < 0
    end
    @test negative > 0
    @test G._zip_rank_cell(1, -800.0, 0.0).logmass ≈ -800 - log(2)
    saturated = G._zip_rank_cell(0, 800.0, 0.0)
    @test saturated.logmass ≈ -log(2)
    @test saturated.score == saturated.weight == saturated.weight_eta == 0.0
    @test G._zip_rank_cell(0, -800.0, 0.0).weight_eta == 0.0
    @test G._zip_rank_cell(2^53, log(2.0^53), 0.0).logmass ≈ -0.5 * log(2pi * 2.0^53) - log(2) atol=1e-12
end

@testset "Structured zero-inflated Poisson frozen joint likelihood and outer gradients" begin
    G = GLLVModels
    Y = [0 1 3 0 2 0 4 2 1 0 0 4 2 0 2 1 2 4;
         1 0 5 2 5 3 0 0 6 4 1 0 0 4 3 2 0 2;
         1 0 0 2 4 1 0 3 1 0 1 0 2 5 0 0 3 0]
    p, n = size(Y)
    groups = repeat(1:6; inner=3)
    K = [0.48^abs(i-j) for i in 1:6, j in 1:6] + 1e-8I
    sources = [SourceCovariance(K; groups, name=:phy, rank=1, unique=true),
               SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name=:tip, rank=1, unique=true)]
    design = G._trait_mean_design(p, n)
    raw = [s.projection * s.covariance * s.projection' for s in sources]
    y = vec(Float64.(Y))
    logfactorials = G.loggamma.(y .+ 1)
    beta = log.([1.8, 3.2, 2.2])
    pi = [0.23, 0.35, 0.48]
    logit = log.(pi ./ (1 .- pi))
    points = (((phy=0, tip=0), -93.0158715316354, 1.1329734529021651),
              ((phy=1, tip=0), -94.3688224120963, 1.1425454039732688),
              ((phy=0, tip=1), -94.6786896859520, 1.1370161890206587),
              ((phy=1, tip=1), -95.9342808089690, 1.2025744310241056))
    for (ranks, expected, eig) in points
        candidates = G._structured_candidate_sources(sources, ranks)
        projected, lift = G._rank_source_span(candidates, raw, p)
        kernel_factors = G._rank_kernel_factors(candidates, lift, p)
        phy = iszero(ranks.phy) ? Float64[] : [0.38, -0.28, 0.31]
        tip = iszero(ranks.tip) ? Float64[] : [0.31, 0.39, -0.34]
        theta = vcat(beta, phy, log.([0.22, 0.27, 0.18]), tip, log.([0.23, 0.21, 0.26]), logit)
        @test length(theta) == 12 + 3sum(values(ranks))
        point = G._zip_rank_point(theta, y, design, candidates, p, logfactorials; lift, kernel_factors)
        @test point.message === nothing
        @test point.value ≈ expected atol=1e-8 rtol=0
        @test point.minimum ≈ eig atol=1e-7 rtol=0
        @test point.mode_gradient <= 1e-10
        fg(v, grad=nothing) = G._zip_rank_fg!(true, grad, v, y, design, projected, candidates, p;
                                              lift, kernel_factors, logfactorials)
        gradient = similar(theta)
        @test fg(theta, gradient) ≈ -expected atol=1e-8 rtol=0
        for j in eachindex(theta)
            step = zeros(length(theta))
            step[j] = 1e-5
            numeric = (fg(theta + step) - fg(theta - step)) / 2e-5
            @test gradient[j] ≈ numeric atol=1e-6 rtol=1e-6
        end
    end
end

@testset "Structured zero-inflated Poisson discrete mass and precision guards" begin
    G = GLLVModels
    regular = G._zip_rank_loading_value([0, 4], Matrix{Float64}(I, 2, 2) .* 0.45,
                                       fill(log(2.8), 2), fill(-log(3), 2))
    @test regular.message === nothing
    @test regular.value ≈ -3.45186714563837 atol=1e-8
    @test regular.minimum ≈ 0.896476867072132 atol=1e-7
    near_arguments = ([0, 4], Matrix{Float64}(I, 2, 2) .* sqrt(1.4657650543785237),
                      fill(1.6760678227196908, 2), fill(-log(3), 2))
    near = G._zip_rank_loading_value(near_arguments...)
    @test near.value == -Inf && occursin("evaluation floor", near.message)
    @test near.minimum ≈ 0.05 atol=1e-8
    @test G._zip_rank_loading_value(near_arguments...; eigmin_floor=-Inf).value ≈ -2.78870477742247 atol=1e-8
    loading = reshape([sqrt(3.3258555333285)], 1, 1)
    arguments = ([0], loading, [1.5692632923285], [0.0])
    positive = G._zip_rank_loading_value(arguments...)
    @test positive.minimum ≈ 0.12 atol=1e-8
    @test positive.value == -Inf && occursin("log mass is positive", positive.message)
    @test positive.raw_value ≈ 0.382278452666069 atol=1e-8
    @test G._zip_rank_loading_value(arguments...; reject_positive=false).value ≈ positive.raw_value
    failed = G._zip_rank_loading_value(arguments...; mode_iterations=0)
    @test failed.value == -Inf && occursin("stationarity", failed.message)
    @test occursin("interior", G._zip_rank_loading_value([0], loading, [0.0], [50.0]).message)
    point = (; zi=[0.4], mode_gradient=1e-12, minimum=0.105, loglik=-5.0)
    @test occursin("0.11 fit threshold", G._zip_rank_diagnostic(point, nothing))
    @test G._zip_rank_diagnostic(merge(point, (; minimum=0.11)), nothing) === nothing
end

@testset "Structured zero-inflated Poisson public selector admission" begin
    G = GLLVModels
    Y = [0 1 3 0 2 0 4 2 1 0 0 4; 1 0 5 2 5 3 0 0 6 4 1 0; 1 0 0 2 4 1 0 3 1 0 1 0]
    groups = repeat(1:4; inner=3)
    sources = [SourceCovariance([0.5^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, mode=:indep)]
    ranks = (phy=[0], tip=[0])
    opts = (; family=zi_poisson(), ranks, criterion=:bic, iterations=0)
    result = select_lv(Y, sources; opts..., site_groups=groups)
    row = only(result.attempts)
    @test row.status === :nonconverged && result.best === nothing
    @test row.nobs == length(Y) && row.npar == 12
    @test row.aic ≈ -2row.loglik + 2row.npar
    @test row.bic ≈ -2row.loglik + log(length(Y)) * row.npar
    @test row.bic_sites ≈ -2row.loglik + log(4) * row.npar
    @test length(row.fit.zi) == size(Y, 1) && all(z -> 0 < z < 1, row.fit.zi)
    @test row.fit.mode_gradient <= 1e-10
    @test row.fit.minimum >= 0.1
    @test row.fit.optimizer_attempts == 1
    @test !only(row.fit.optimizer_diagnostics).accepted
    @test_throws r"blocked CV requires site_groups" select_lv(Y, sources; family=opts.family, ranks, criterion=:blocked_cv)
    @test_throws r"blocked CV requires site_groups" fit_gllvm(Y, sources; family=opts.family, ranks, criterion=:blocked_cv)
    @test_throws r"zero and positive counts" select_lv(Y, sources; opts..., mask=Y .> 0)
    @test_throws r"zero and positive counts" select_lv(Y .+ 1, sources; opts...)
    @test_throws r"zero and positive counts" select_lv(zeros(Int, size(Y)), sources; opts...)
    @test_throws ArgumentError select_lv(Y .+ 0.15, sources; opts...)
    @test_throws r"no trial counts" select_lv(Y, sources; opts..., N=ones(Int, size(Y)))
    @test_throws r"intercepts per trait" select_lv(Y, sources; opts..., X=ones(length(Y), 1))
end

@testset "Structured ZIP blocked scores match the four fixed held controls" begin
    G = GLLVModels
    train_y = [0 1 3 0 4]
    training = collect(1:5)
    groups = [ones(Int, 5); fill(2, 4)]
    beta = log(2.8)
    zero_logit = log(0.29 / 0.71)
    theta = [beta, 0.0, zero_logit]
    train_ll = -8.78032973002786
    sd = sqrt.([0.24, 0.31])
    fixtures = ((0.0, [0 2 3 0], -6.09851270979278),
                (0.42, [0 2 3 0], -6.03764433106651),
                (0.42, [0 5 3 0], -7.17179567642766),
                (0.42, [4 2 3 0], -7.50915329367648))
    for (rho, held, expected) in fixtures
        K = (sd * sd') .* [1.0 rho; rho 1.0]
        sources = [SourceCovariance(K; groups, name=:phy, mode=:indep)]
        function fixed(data, train_sources)
            @test data == train_y
            @test only(train_sources).projection == only(sources).projection[training, :]
            point = G._zip_rank_cv_point(data, train_sources, theta)
            @test point.value ≈ train_ll atol=1e-9
            return G.ZIPRankSourcesFit([beta], [zero_logit], [0.29], [ones(1, 1)], theta,
                train_ll, length(data), true, 0.0, point.mode_gradient, point.minimum, 0, NamedTuple[])
        end
        Y = hcat(train_y, held)
        @test G._structured_zip_cv_score(Y, training, sources, fixed) ≈ expected atol=1e-8 rtol=0
    end
end

@testset "Structured ZIP rejects a positive held score above the precision floor" begin
    G = GLLVModels
    # This held group's isolated Laplace log mass is +0.382. The
    # independent training group keeps the full joint log mass negative.
    sources = [SourceCovariance(Diagonal([0.24, 3.3258555333285]); groups=[1, 1, 2],
                                name=:phy, mode=:indep)]
    Y = [0 4 0]
    theta = [1.5692632923285, 0.0, 0.0]
    function fixed(data, train_sources)
        point = G._zip_rank_cv_point(data, train_sources, theta)
        return G.ZIPRankSourcesFit(theta[1:1], theta[3:3], [0.5], [ones(1, 1)], theta,
            point.value, length(data), true, 0.0, point.mode_gradient, point.minimum, 0, NamedTuple[])
    end
    joint = G._zip_rank_cv_point(Y, sources, theta)
    @test joint.message === nothing && joint.value < 0
    @test joint.minimum ≈ 0.12 atol=1e-8
    @test_throws r"held log probability must be finite and nonpositive" G._structured_zip_cv_score(Y, [1, 2], sources, fixed)
end

@testset "Structured ZIP blocked CV fits training counts only" begin
    G = GLLVModels
    group_counts = [0 0 2 4 2 3; 0 1 4 5 7 6; 0 0 1 2 2 3; 0 3 4 6 4 6;
                    0 1 2 3 3 4; 0 0 3 5 5 5; 0 2 3 4 4 4; 0 1 2 2 3 4]
    Y = reshape(vec(permutedims(group_counts)), 1, :)
    groups = repeat(1:8; inner=6)
    folds = repeat(1:4; inner=12)
    training = findall(!=(2), folds)
    changed = copy(Y)
    changed[findfirst(==(2), folds)] = 5
    sources = [SourceCovariance([0.62^abs(i-j) for i in 1:8, j in 1:8]; groups, name=:phy, mode=:indep)]
    fitted = G.ZIPRankSourcesFit[]
    function train(data, candidates)
        @test data == Y[:, training]
        fit = G._fit_zip_rank_sources(data, candidates; g_tol=1e-6, iterations=500, optimizer=nothing)
        push!(fitted, fit)
        return fit
    end
    base = G._structured_zip_cv_score(Y, training, sources, train)
    perturb = G._structured_zip_cv_score(changed, training, sources, train)
    @test isfinite(base) && isfinite(perturb) && max(base, perturb) <= 0
    @test abs(base - perturb) > 1e-6
    @test fitted[1].parameters == fitted[2].parameters
    @test fitted[1].logit_zi == fitted[2].logit_zi
    @test fitted[1].loglik == fitted[2].loglik
    @test fitted[1].trait_covariances == fitted[2].trait_covariances

    options = (; family=zi_poisson(), ranks=(phy=[0],), criterion=:blocked_cv, site_groups=groups, folds)
    selected = select_lv(Y, sources; options...)
    @test selected.complete && selected.best.fit.converged
    @test selected.best.folds[2].log_score == base
    @test selected.best.blocked_cv ≈ -sum(f -> f.log_score, selected.best.folds)
    shortcut = with_logger(NullLogger()) do
        fit_gllvm(Y, sources; options...)
    end
    @test shortcut.parameters == selected.best.fit.parameters
    @test shortcut.loglik == selected.best.fit.loglik
end

@testset "Structured ZIP declines a required training fold without both count outcomes" begin
    source = SourceCovariance([0.5^abs(i-j) for i in 1:4, j in 1:4];
                              groups=repeat(1:4; inner=2), name=:phy, mode=:indep)
    site_groups = repeat(1:4; inner=2)
    folds = repeat(1:2; inner=4)
    no_training_zero = [0 0 0 0 1 2 3 1; 0 1 0 2 0 1 0 2]
    no_training_positive = [1 2 3 1 0 0 0 0; 0 1 0 2 0 1 0 2]
    options = (; family=zi_poisson(), ranks=(phy=[0],), criterion=:blocked_cv, site_groups, folds, iterations=0)
    for Y in (no_training_zero, no_training_positive)
        result = select_lv(Y, [source]; options...)
        row = only(result.attempts)
        @test !result.complete && result.best === nothing && row.status === :incomplete
        @test ismissing(row.blocked_cv)
        @test ismissing(row.folds[1].log_score) && occursin("zero and positive counts", row.folds[1].message)
        @test with_logger(NullLogger()) do
            fit_gllvm(Y, [source]; options...) === nothing
        end
    end
    @test_throws r"more than one fold" select_lv(no_training_zero, [source];
        options..., folds=[1, 2, 1, 1, 2, 2, 2, 2])
end

@testset "Masked ZIP likelihood and gradients gather cells in both source spans" begin
    G = GLLVModels
    Y = [0 2 -9 5 0 2; 4 0 2 0 -9 0]
    mask = Y .>= 0
    observed = G._zip_rank_observed(Y, mask)
    p, n = size(Y)
    design = G._trait_mean_design(p, n)[observed.cells, :]
    normalizers = G._zi_rank_normalizers(observed.y, nothing)
    theta = [log(2.1), log(2.5), 0.18, -0.23, log(0.31), log(0.27), -0.23, 0.41]
    for groups in (1:n, repeat(1:3; inner=2))
        q = length(unique(groups))
        K = [0.45^abs(i-j) for i in 1:q, j in 1:q]
        sources = [SourceCovariance(K; groups, name=:phy, rank=1, unique=true)]
        raw = [s.projection * s.covariance * s.projection' for s in sources]
        projected, lift = G._rank_source_span(sources, raw, p)
        kernel_factors = G._rank_kernel_factors(sources, lift, p)
        @test (lift === nothing) == (q == n)
        lift === nothing || (lift = lift[observed.cells, :])
        trait_covariance = only(G._source_trait_covariances(sources, p, theta[3:6]))
        V = kron(only(raw), trait_covariance)[observed.cells, observed.cells]
        factor = eigen(Symmetric(V))
        active = factor.values .> 0
        loading = factor.vectors[:, active] .* sqrt.(factor.values[active])'
        expected = G._zip_rank_loading_value(observed.y, loading, theta[observed.traits],
                                             theta[6 .+ observed.traits])
        @test expected.message === nothing
        point = G._zip_rank_cv_point(Y, sources, theta; mask)
        @test point.message === nothing
        @test point.value ≈ expected.value atol=1e-9 rtol=0
        fg(v, grad=nothing) = G._zip_rank_fg!(true, grad, v, observed.y, design, projected, sources, p;
                                               lift, kernel_factors, logfactorials=normalizers, observed)
        gradient = similar(theta)
        @test fg(theta, gradient) ≈ -point.value atol=1e-9 rtol=0
        for j in eachindex(theta)
            step = zeros(length(theta))
            step[j] = 1e-5
            numeric = (fg(theta + step) - fg(theta - step)) / 2e-5
            @test gradient[j] ≈ numeric atol=1e-6 rtol=1e-6
        end
    end
end

@testset "Masked ZIP public rank criteria and blocked prediction" begin
    G = GLLVModels
    group_counts = [0 0 2 4 2 3; 0 1 4 5 7 6; 0 0 1 2 2 3; 0 3 4 6 4 6;
                    0 1 2 3 3 4; 0 0 3 5 5 5; 0 2 3 4 4 4; 0 1 2 2 3 4]
    Y = reshape(Float64.(vec(permutedims(group_counts))), 1, :)
    groups = repeat(1:8; inner=6)
    folds = repeat(1:4; inner=12)
    mask = trues(size(Y))
    mask[:, 7:12] .= false
    mask[:, [4, 17, 27, 42]] .= false
    Y[.!mask] .= NaN
    missing_y = Matrix{Union{Missing,Float64}}(Y)
    missing_y[.!mask] .= missing
    sources = [SourceCovariance([0.62^abs(i-j) for i in 1:8, j in 1:8]; groups, name=:phy, mode=:indep)]
    options = (; family=zi_poisson(), ranks=(phy=[0],), site_groups=groups)
    explicit = select_lv(Y, sources; options..., criterion=:bic_sites, mask)
    inferred = select_lv(missing_y, sources; options..., criterion=:bic)
    @test explicit.complete && inferred.complete
    @test explicit.observation_mask == inferred.observation_mask == mask
    ic = explicit.best
    @test ic.fit.parameters == inferred.best.fit.parameters
    @test ic.nobs == count(mask) && ic.npar == 3
    @test ic.aic ≈ -2ic.loglik + 2ic.npar
    @test ic.bic ≈ -2ic.loglik + log(count(mask)) * ic.npar
    @test ic.bic_sites ≈ -2ic.loglik + log(7) * ic.npar

    cv_options = (; options..., criterion=:blocked_cv, folds)
    cv = select_lv(Y, sources; cv_options..., mask)
    @test cv.complete && cv.best.fit.converged
    @test cv.best.folds[1].n_train == count(mask[:, folds .!= 1])
    @test cv.best.folds[1].n_held == count(mask[:, folds .== 1])
    @test cv.best.folds[1].groups_train == 6 && cv.best.folds[1].groups_held == 1
    @test cv.best.blocked_cv ≈ -sum(row -> row.log_score, cv.best.folds)
    shortcut = with_logger(NullLogger()) do
        fit_gllvm(missing_y, sources; cv_options...)
    end
    @test shortcut.parameters == cv.best.fit.parameters

    training = findall(!=(2), folds)
    changed = copy(Y)
    changed[findfirst(==(2), folds)] = 4
    function train(data, candidates, trials, measured)
        @test trials === nothing
        @test isequal(data, Y[:, training])
        @test measured == mask[:, training]
        @test only(candidates).projection == only(sources).projection[training, :]
        return G._fit_zip_rank_sources(data, candidates; g_tol=1e-6, iterations=500,
                                      optimizer=nothing, mask=measured)
    end
    base = G._structured_zip_cv_point(Y, training, sources, train; mask)
    perturbed = G._structured_zip_cv_point(changed, training, sources, train; mask)
    @test base.fit.parameters == perturbed.fit.parameters
    @test base.train.value == perturbed.train.value
    @test base.held_score == cv.best.folds[2].log_score
    @test perturbed.held_score < 0 && abs(base.held_score - perturbed.held_score) > 1e-6

    no_hold = copy(mask)
    no_hold[:, folds .== 1] .= false
    failed = select_lv(Y, sources; cv_options..., mask=no_hold, iterations=0)
    first_fold = first(only(failed.attempts).folds)
    @test !failed.complete && failed.best === nothing
    @test first_fold.n_held == first_fold.groups_held == 0 && ismissing(first_fold.log_score)
    @test occursin("no observed held responses", first_fold.message)
    @test_throws r"more than one fold" select_lv(Y, sources; cv_options..., mask,
        folds=[2; folds[2:end]])
    @test_throws r"complete responses" select_lv(Y, sources; options..., criterion=:bic,
        family=zi_nbinom2(), mask)
    @test_throws r"marks.*missing|missing.*observed" select_lv(missing_y, sources; options...,
        criterion=:bic, mask=trues(size(Y)))
end
