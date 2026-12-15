using Distributions: NegativeBinomial
using ForwardDiff, GLLVModels, LinearAlgebra, Random, Test

@testset "Structured ZINB2 observed cell derivatives" begin
    G = GLLVModels
    function density(y, eta, logit, logsize)
        pi = inv(1 + exp(-logit))
        r, mu = exp(logsize), exp(eta)
        d = r * log(r / (r + mu)) + y * log(mu / (r + mu)) +
            G.loggamma(r + y) - G.loggamma(r) - G.loggamma(Float64(y) + 1)
        return iszero(y) ? log(pi + (1-pi) * exp(d)) : log1p(-pi) + d
    end
    d1 = ForwardDiff.derivative
    negative = 0
    for y in (0, 4), eta in (-1.1, 0.8, 2.1), logit in (-1.3, 0.25), size in (0.9, 4.3)
        s = log(size)
        u(e, l, t) = d1(x -> density(y, x, l, t), e)
        w(e, l, t) = -d1(x -> u(x, l, t), e)
        point = G._zinb2_rank_cell(y, eta, logit, size)
        @test point.logmass ≈ density(y, eta, logit, s) atol=1e-12
        @test point.score ≈ u(eta, logit, s) atol=1e-12
        @test point.weight ≈ w(eta, logit, s) atol=1e-12
        @test point.weight_eta ≈ d1(x -> w(x, logit, s), eta) atol=1e-11
        @test point.density_logit ≈ d1(x -> density(y, eta, x, s), logit) atol=1e-12
        @test point.score_logit ≈ d1(x -> u(eta, x, s), logit) atol=1e-12
        @test point.weight_logit ≈ d1(x -> w(eta, x, s), logit) atol=1e-11
        @test point.density_size ≈ d1(x -> density(y, eta, logit, x), s) atol=1e-12
        @test point.score_size ≈ d1(x -> u(eta, logit, x), s) atol=1e-12
        @test point.weight_size ≈ d1(x -> w(eta, logit, x), s) atol=1e-11
        negative += point.weight < 0
    end
    @test negative > 0
    @test isfinite(G._zinb2_rank_cell(4, -800.0, 0.0, 1.9).logmass)
    @test isfinite(G._zinb2_rank_cell(4, 800.0, 0.0, 1.9).logmass)
    @test G._zinb2_rank_cell(0, 800.0, 0.0, 1.9).logmass ≈ -log(2)
end

@testset "Structured ZINB2 frozen joint likelihood and gradient" begin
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
    family = zi_nbinom2()
    beta = log.([1.8, 3.2, 2.2])
    pi = [0.23, 0.35, 0.48]
    logit = log.(pi ./ (1 .- pi))
    sizes = [0.9, 2.6, 6.1]
    points = (
        ((phy=0, tip=0), -96.9455097354927, 1.061466133016729,
         [0.16883494828897402,-1.1920625995440921,-1.2625607000435912,
          -1.4648836469013038,-1.4887349556669283,-1.8779142305220677,
          2.7178919367662675,1.19887268430605,0.25975929407411069]),
        ((phy=1, tip=0), -97.9112372975143, 1.08667165232568,
         [0.20247594871400887,-1.2201823375396577,-1.2907602016727366,
          -1.4746179101871502,-1.4982925822153468,-1.885655458521863,
          2.5673769239692428,1.1226992712203461,0.24252831600078598]),
        ((phy=0, tip=1), -98.228703249573, 1.076318545375725,
         [0.17301293373422516,-1.1055756948807165,-1.3943586782395683,
          -1.4577445710828436,-1.4680721423631169,-1.9142409732070784,
          2.6196266135565072,1.0361075068765015,0.23078958435467606]),
        ((phy=1, tip=1), -99.120740417661, 1.1257203441218735,
         [0.23730554229614395,-1.1575084072072701,-1.3705598426216676,
          -1.4698312958078874,-1.4735465820853235,-1.9231487591719487,
          2.446533194602484,0.98585991381921878,0.2174130395593368]),
    )
    for (ranks, expected, eig, native_gradient) in points
        candidates = G._structured_candidate_sources(sources, ranks)
        projected, lift = G._rank_source_span(candidates, raw, p)
        kernel_factors = G._rank_kernel_factors(candidates, lift, p)
        phy = iszero(ranks.phy) ? Float64[] : [0.38, -0.28, 0.31]
        tip = iszero(ranks.tip) ? Float64[] : [0.31, 0.39, -0.34]
        theta = vcat(beta, phy, log.([0.22, 0.27, 0.18]), tip, log.([0.23, 0.21, 0.26]), logit, log.(sizes))
        @test length(theta) == 15 + 3sum(values(ranks))
        point = G._zip_rank_point(theta, y, design, candidates, p, logfactorials; lift, kernel_factors, family)
        @test point.message === nothing
        @test point.value ≈ expected atol=1e-8 rtol=0
        @test point.minimum ≈ eig atol=1e-7 rtol=0
        @test count(<(0), point.weight) == 14
        @test point.mode_gradient <= 1e-10
        fg(v, grad=nothing) = G._zip_rank_fg!(true, grad, v, y, design, projected, candidates, p;
                                            lift, kernel_factors, logfactorials, family)
        gradient = similar(theta)
        @test fg(theta, gradient) ≈ -expected atol=1e-8 rtol=0
        @test -[gradient[1:p]; gradient[end-2p+1:end]] ≈ native_gradient atol=1e-7 rtol=0
        for j in eachindex(theta)
            step = zeros(length(theta))
            step[j] = 1e-5
            numeric = (fg(theta + step) - fg(theta - step)) / 2e-5
            @test gradient[j] ≈ numeric atol=1e-6 rtol=1e-6
        end
    end
end

@testset "Structured ZINB2 numerical and public admission guards" begin
    G = GLLVModels
    loading = 0.45 .* Matrix{Float64}(I, 2, 2)
    regular = G._zip_rank_loading_value([0, 4], loading, fill(log(2.8), 2), fill(-log(3), 2);
                                       sizes=fill(4.3, 2))
    @test regular.message === nothing
    @test regular.value ≈ -3.56601451914031 atol=1e-8
    @test regular.minimum ≈ 0.9521905429914356 atol=1e-7
    @test all(r -> occursin("strictly between", G._zip_rank_loading_value(
        [0, 4], loading, fill(log(2.8), 2), fill(-log(3), 2); sizes=[r, 4.3]).message),
        (1e-6, 1e4, Inf, NaN))
    singular = G._zip_rank_loading_value([0, 4], sqrt(2.4431543435502596) .* Matrix{Float64}(I, 2, 2),
        fill(2.1511887760281585, 2), fill(-log(3), 2); sizes=fill(4.3, 2))
    @test singular.value == -Inf && occursin("evaluation floor", singular.message)
    @test singular.minimum ≈ 0.05 atol=1e-8
    positive = G._zip_rank_loading_value([0], reshape([sqrt(5.1278598318698547)], 1, 1),
                                         [1.960418316670234], [0.0]; sizes=[4.3])
    @test positive.minimum ≈ 0.12 atol=1e-8
    @test positive.value == -Inf && occursin("log mass is positive", positive.message)
    @test positive.raw_value ≈ 0.392571468026535 atol=1e-8
    point = (; beta=[0.2], zi=[0.4], sizes=[4.3], mode_gradient=1e-12, minimum=0.105, loglik=-5.0)
    @test occursin("0.11 fit threshold", G._zinb2_rank_diagnostic(point, nothing))
    @test occursin("strictly between", G._zinb2_rank_diagnostic(merge(point, (; sizes=[1e4])), nothing))

    Y = [0 1 3 0 2 0 4 2 1 0 0 4; 1 0 5 2 5 3 0 0 6 4 1 0; 1 0 0 2 4 1 0 3 1 0 1 0]
    groups = repeat(1:4; inner=3)
    sources = [SourceCovariance([0.5^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, mode=:indep)]
    ranks = (phy=[0], tip=[0])
    opts = (; family=zi_nbinom2(), ranks, criterion=:bic, iterations=0)
    result = select_lv(Y, sources; opts..., site_groups=groups)
    row = only(result.attempts)
    @test row.status === :nonconverged && result.best === nothing
    @test row.nobs == length(Y) && row.npar == 15
    @test row.aic ≈ -2row.loglik + 2row.npar
    @test row.bic ≈ -2row.loglik + log(length(Y)) * row.npar
    @test row.bic_sites ≈ -2row.loglik + log(4) * row.npar
    @test row.fit isa G.ZINB2RankSourcesFit
    @test row.fit.sizes == exp.(row.fit.parameters[end-2:end])
    @test all(r -> 1e-6 < r < 1e4, row.fit.sizes)
    @test all(z -> 0 < z < 1, row.fit.zi)
    @test row.fit.mode_gradient <= 1e-10 && row.fit.minimum >= 0.1
    @test_throws r"zero-inflated NB2 blocked CV requires site_groups" select_lv(Y, sources;
        family=opts.family, ranks, criterion=:blocked_cv)
    @test_throws r"zero-inflated NB2 blocked CV requires site_groups" fit_gllvm(Y, sources;
        family=opts.family, ranks, criterion=:blocked_cv)
    @test_throws r"zero and positive counts" select_lv(Y, sources; opts..., mask=Y .> 0)
    @test_throws r"zero and positive counts" select_lv(Y .+ 1, sources; opts...)
    @test_throws r"zero and positive counts" select_lv(zeros(Int, size(Y)), sources; opts...)
    @test_throws r"no trial counts" select_lv(Y, sources; opts..., N=ones(Int, size(Y)))
end

@testset "Structured ZINB2 blocked scores match signed held controls" begin
    G = GLLVModels
    family = zi_nbinom2()
    train_y = [0 1 3 0 4]
    training = 1:5
    groups = [ones(Int, 5); fill(2, 4)]
    beta = log(2.8)
    zero_logit = log(0.29 / 0.71)
    size_nb = 4.3
    theta = [beta, 0.0, zero_logit, log(size_nb)]
    train_ll = -8.811138139195
    sd = sqrt.([0.24, 0.31])
    fixtures = ((0.0, [0 2 3 0], -6.22094733357396),
                (0.42, [0 2 3 0], -6.17224707496265),
                (0.42, [0 5 3 0], -7.28539538917996),
                (0.42, [4 2 3 0], -7.91364186098097))
    for (rho, held, expected) in fixtures
        K = (sd * sd') .* [1.0 rho; rho 1.0]
        sources = [SourceCovariance(K; groups, name=:phy, mode=:indep)]
        function fixed(data, train_sources)
            @test data == train_y
            @test only(train_sources).projection == only(sources).projection[training, :]
            point = G._zip_rank_cv_point(data, train_sources, theta; family)
            @test point.value ≈ train_ll atol=1e-9
            @test any(<(0), point.weight)
            return G.ZINB2RankSourcesFit([beta], [zero_logit], [0.29], [ones(1, 1)], theta,
                train_ll, length(data), true, 0.0, point.mode_gradient, point.minimum, 0, NamedTuple[], [size_nb])
        end
        Y = hcat(train_y, held)
        @test G._structured_zip_cv_score(Y, training, sources, fixed; family) ≈ expected atol=1e-8 rtol=0
    end
end

@testset "Structured ZINB2 rejects positive held mass" begin
    G = GLLVModels
    family = zi_nbinom2()
    sources = [SourceCovariance(Diagonal([0.24, 5.1278598318698547]); groups=[1, 1, 2],
                                name=:phy, mode=:indep)]
    Y = [0 4 0]
    theta = [1.960418316670234, 0.0, 0.0, log(4.3)]
    function fixed(data, train_sources)
        point = G._zip_rank_cv_point(data, train_sources, theta; family)
        return G.ZINB2RankSourcesFit(theta[1:1], theta[3:3], [0.5], [ones(1, 1)], theta,
            point.value, length(data), true, 0.0, point.mode_gradient, point.minimum, 0, NamedTuple[], [4.3])
    end
    joint = G._zip_rank_cv_point(Y, sources, theta; family)
    @test joint.message === nothing && joint.value < 0
    @test joint.minimum ≈ 0.12 atol=1e-8
    @test_throws r"ZINB2 held log probability must be finite and nonpositive" G._structured_zip_cv_score(
        Y, [1, 2], sources, fixed; family)
end

@testset "Structured ZINB2 blocked CV fits training counts only" begin
    G = GLLVModels
    family = zi_nbinom2()
    rng = MersenneTwister(15061)
    ngroups = 16
    groups = repeat(1:ngroups; inner=12)
    means = exp.(log(5) .+ 0.45 .* randn(rng, ngroups))
    Y = reshape([rand(rng) < 0.23 ? 0 : rand(rng, NegativeBinomial(2.0, 2 / (2 + means[j])))
                 for j in groups], 1, :)
    folds = 1 .+ iseven.(groups)
    training = findall(==(1), folds)
    changed = copy(Y)
    changed[findfirst(==(2), folds)] += 6
    K = [0.62^abs(i-j) for i in 1:ngroups, j in 1:ngroups]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep)]
    fitted = G.ZINB2RankSourcesFit[]
    function train(data, candidates)
        @test data == Y[:, training]
        fit = G._fit_zip_rank_sources(data, candidates; g_tol=1e-6, iterations=500, optimizer=nothing, family)
        push!(fitted, fit)
        return fit
    end
    base = G._structured_zip_cv_score(Y, training, sources, train; family)
    perturb = G._structured_zip_cv_score(changed, training, sources, train; family)
    @test isfinite(base) && isfinite(perturb) && max(base, perturb) <= 0
    @test abs(base - perturb) > 1e-6
    @test fitted[1].parameters == fitted[2].parameters
    @test fitted[1].loglik == fitted[2].loglik
    @test fitted[1].sizes == fitted[2].sizes
    @test fitted[1].logit_zi == fitted[2].logit_zi
    @test fitted[1].trait_covariances == fitted[2].trait_covariances
    @test G.nobs(fitted[1]) == length(training) && G.dof(fitted[1]) == 4

    options = (; family, ranks=(phy=[0],), criterion=:blocked_cv, site_groups=groups, folds)
    selected = select_lv(Y, sources; options...)
    @test selected.complete && selected.best.fit isa G.ZINB2RankSourcesFit
    @test only(filter(f -> f.fold == 2, selected.best.folds)).log_score == base
    @test selected.best.blocked_cv ≈ -sum(f -> f.log_score, selected.best.folds)
    @test G.nobs(selected.best.fit) == length(Y) && G.dof(selected.best.fit) == 4
end

@testset "Structured ZINB2 declines a degenerate training fold" begin
    site_groups = repeat(1:4; inner=2)
    folds = repeat(1:2; inner=4)
    source = SourceCovariance([0.5^abs(i-j) for i in 1:4, j in 1:4];
                              groups=site_groups, name=:phy, mode=:indep)
    options = (; family=zi_nbinom2(), ranks=(phy=[0],), criterion=:blocked_cv, site_groups, folds, iterations=0)
    for Y in ([0 0 0 0 1 2 3 1], [1 2 3 1 0 0 0 0])
        result = select_lv(Y, [source]; options...)
        row = only(result.attempts)
        @test !result.complete && result.best === nothing && row.status === :incomplete
        @test ismissing(row.blocked_cv)
        @test ismissing(row.folds[1].log_score) && occursin("zero and positive counts", row.folds[1].message)
    end
    @test_throws r"more than one fold" select_lv([0 0 0 0 1 2 3 1], [source];
        options..., folds=[1, 2, 1, 1, 2, 2, 2, 2])
end

@testset "Masked ZINB2 gathers distinct sizes and sums their adjoints by trait" begin
    G = GLLVModels
    family = zi_nbinom2()
    Y = [0 2 -9 5 0 2; 4 -9 2 0 -9 0]
    mask = Y .>= 0
    observed = G._zip_rank_observed(Y, mask; family)
    p, n = size(Y)
    design = G._trait_mean_design(p, n)[observed.cells, :]
    logfactorials = G._zi_rank_normalizers(observed.y, nothing)
    sizes = [1.3, 4.7]
    theta = [log(2.1), log(2.5), 0.18, -0.23, log(0.31), log(0.27), -0.23, 0.41, log.(sizes)...]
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
            theta[6 .+ observed.traits]; sizes=sizes[observed.traits])
        swapped = G._zip_rank_loading_value(observed.y, loading, theta[observed.traits],
            theta[6 .+ observed.traits]; sizes=reverse(sizes)[observed.traits])
        point = G._zip_rank_cv_point(Y, sources, theta; family, mask)
        @test expected.message === point.message === swapped.message === nothing
        @test abs(swapped.value - expected.value) > 1e-2
        @test point.value ≈ expected.value atol=1e-9 rtol=0
        fg(v, grad=nothing) = G._zip_rank_fg!(true, grad, v, observed.y, design, projected, sources, p;
                                              lift, kernel_factors, logfactorials, family, observed)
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

@testset "Masked ZINB2 criteria, training-only prediction, and shortcut" begin
    G = GLLVModels
    family = zi_nbinom2()
    rng = MersenneTwister(15061)
    ngroups = 20
    groups = repeat(1:ngroups; inner=16)
    sizes = (1.5, 5.0)
    means = exp.(log.([7.0, 13.0]) .+ 0.35 .* randn(rng, 2, ngroups))
    Y = [rand(rng) < 0.25 ? 0 : rand(rng, NegativeBinomial(sizes[t],
             sizes[t] / (sizes[t] + means[t,j]))) for t in 1:2, j in groups]
    mask = trues(size(Y))
    mask[:, groups .== 3] .= false
    mask[1, 2:9:end] .= false
    mask[2, 7:13:end] .= false
    Y[.!mask] .= -9
    missing_y = Matrix{Union{Missing,Int}}(Y)
    missing_y[.!mask] .= missing
    K = [0.62^abs(i-j) for i in 1:ngroups, j in 1:ngroups]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep)]
    options = (; family, ranks=(phy=[0],), site_groups=groups)
    ic = select_lv(Y, sources; options..., criterion=:bic_sites, mask)
    inferred = select_lv(missing_y, sources; options..., criterion=:bic)
    @test ic.observation_mask == inferred.observation_mask == mask
    @test ic.complete && inferred.complete
    @test ic.best.fit.parameters == inferred.best.fit.parameters
    @test ic.best.fit isa G.ZINB2RankSourcesFit
    @test 1e-6 < ic.best.fit.sizes[1] < ic.best.fit.sizes[2] < 1e4
    @test ic.best.nobs == count(mask) && ic.best.npar == 8
    @test ic.best.aic ≈ -2ic.best.loglik + 2ic.best.npar
    @test ic.best.bic ≈ -2ic.best.loglik + log(count(mask)) * ic.best.npar
    @test ic.best.bic_sites ≈ -2ic.best.loglik + log(ngroups - 1) * ic.best.npar
    warm = only(select_lv(Y, sources; options..., criterion=:bic, mask, iterations=0).attempts).fit
    for t in 1:2
        measured = reshape(Y[t, mask[t, :]], 1, :)
        _, _, _, logsize = G._zi_twin_warmstart(family, measured, nothing, 0)
        @test warm.parameters[end-2+t] == only(logsize)
    end

    folds = 1 .+ iseven.(groups)
    cv_options = (; options..., criterion=:blocked_cv, folds)
    cv = select_lv(Y, sources; cv_options..., mask)
    @test cv.complete && cv.best.fit.parameters == ic.best.fit.parameters
    @test cv.best.blocked_cv ≈ -sum(f -> f.log_score, cv.best.folds)
    for fold in cv.best.folds
        held_columns = folds .== fold.fold
        @test fold.n_train == count(mask[:, .!held_columns])
        @test fold.n_held == count(mask[:, held_columns])
        @test fold.groups_train + fold.groups_held == ngroups - 1
    end
    shortcut = fit_gllvm(missing_y, sources; cv_options...)
    @test shortcut.parameters == cv.best.fit.parameters

    training = findall(==(1), folds)
    measured_held = mask .& reshape(folds .== 2, 1, :)
    changed = copy(Y)
    changed[findfirst(measured_held)] += 6
    function train(data, candidates, trials, training_mask)
        @test data == Y[:, training] && training_mask == mask[:, training] && trials === nothing
        return G._fit_zip_rank_sources(data, candidates; family, g_tol=1e-6,
                                        iterations=500, optimizer=nothing, mask=training_mask)
    end
    base = G._structured_zip_cv_point(Y, training, sources, train; family, mask)
    perturbed = G._structured_zip_cv_point(changed, training, sources, train; family, mask)
    @test base.fit.parameters == perturbed.fit.parameters
    @test base.train.value == perturbed.train.value
    @test base.held_score == only(filter(f -> f.fold == 2, cv.best.folds)).log_score
    @test perturbed.held_score < 0 && abs(base.held_score - perturbed.held_score) > 1e-6

    # One fold loses every measured zero for trait 1 while the full data keep both outcomes.
    no_training_zero = copy(mask)
    no_training_zero[1, (folds .== 2) .& iszero.(Y[1, :])] .= false
    failed = select_lv(Y, sources; cv_options..., mask=no_training_zero, iterations=0)
    @test !failed.complete && failed.best === nothing
    first_fold = first(only(failed.attempts).folds)
    @test ismissing(first_fold.log_score) && occursin("zero and positive counts", first_fold.message)
    @test first_fold.n_train == count(no_training_zero[:, folds .!= 1])
    @test_throws r"marks.*missing|missing.*observed" select_lv(missing_y, sources; options...,
        criterion=:bic, mask=trues(size(Y)))
end

@testset "Masked ZINB2 refuses confounded source diagonals" begin
    Y = [0 4 0 -9; 0 2 0 4]
    mask = Y .>= 0
    iid = Matrix{Float64}(I, 4, 4)
    K = copy(iid)
    K[1, 4] = K[4, 1] = 0.5
    groups = 1:size(Y, 2)
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(iid; groups, name=:tip, mode=:indep)]
    result = select_lv(Y, sources; family=zi_nbinom2(), ranks=(phy=[0], tip=[0]),
                       criterion=:bic, mask, iterations=0)
    @test !result.complete && result.best === nothing
    @test occursin("source diagonals are confounded on observed units for trait row 1",
                  only(result.attempts).message)
end
