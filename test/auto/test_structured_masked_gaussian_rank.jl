using DelimitedFiles, GLLVModels, LinearAlgebra, Logging, Random, Test

@testset "Gaussian kernel restarts respect caller-supplied controls" begin
    groups = collect(1:6)
    Y = [sin(i + j) for i in 1:2, j in groups]
    K = [0.6^abs(i-j) for i in groups, j in groups]
    sources = [SourceCovariance(K; groups, name, rank=1, unique=true)
               for name in (:left, :right)]
    options = (; ranks=(left=[1], right=[1]), criterion=:blocked_cv,
                folds=repeat(1:2; inner=3), sigma_eps_fixed=.25, gaussian_restarts=true)
    @test_throws r"default optimizer controls" select_lv(Y, sources; options..., optimizer=:lbfgs)
    @test_throws r"default optimizer controls" select_lv(Y, sources; options..., iterations=25)
    @test_throws r"positive-rank latent sources" select_lv(Y, sources;
        merge(options, (; ranks=(left=[0], right=[1])))...)
    zero_companion = [sources[1], SourceCovariance(K; groups, name=:right, mode=:indep)]
    @test_throws r"positive-rank latent sources" select_lv(Y, zero_companion;
        merge(options, (; ranks=(left=[1],)))...)
    @test_throws r"non-nothing fold labels" select_lv(Y, sources;
        merge(options, (; folds=[nothing, nothing, nothing, 2, 2, 2]))...)
end

@testset "Gaussian kernel restart records identify training folds and the refit" begin
    assets = joinpath(pkgdir(GLLVModels), "docs", "src", "assets")
    asset(name) = joinpath(assets, "structured-rank-two-kernel-$name.csv")
    data, _ = readdlm(asset("responses"), ','; header=true)
    Y = permutedims(map(x -> x == "NA" ? missing : Float64(x), data[:, 3:end]))
    groups = collect(axes(Y, 2))
    folds = Int.(data[:, 2])
    sources = [SourceCovariance(readdlm(asset(string(name)), ',', Float64) + 1e-8I;
                               groups, name, rank=1, unique=true)
               for name in (:left, :right)]
    selection = select_lv(Y, sources; ranks=(left=[1], right=[1]), criterion=:blocked_cv,
                          site_groups=groups, folds, sigma_eps_fixed=.25,
                          gaussian_restarts=true, g_tol=1e-5)
    @test selection.complete
    @test selection.best.fit.observations == 98
    records = selection.restart_attempts
    @test length(records) == 5
    @test [record.fold for record in records] == [unique(folds); nothing]
    @test all(record -> [attempt.budget for attempt in record.attempts] == [500, 500, 500], records)
end

@testset "Repeated Gaussian blocked CV validates the groups in each fold" begin
    labels = collect(1:40)
    groups = repeat(labels; inner=2)
    folds = repeat(1:4; inner=20)
    Y = [sin(trait + column / 3) for trait in 1:3, column in eachindex(groups)]
    K = [0.6^abs(i-j) for i in labels, j in labels]
    indicator = Float64.(labels .<= 10)
    sources = [SourceCovariance(K; groups, name=:left, mode=:indep),
               SourceCovariance(K + .3 * indicator * indicator'; groups, name=:right, mode=:indep)]
    options = (; ranks=(left=0:0, right=0:0), criterion=:blocked_cv, iterations=0)
    @test_throws r"requires site_groups" select_lv(Y, sources; options..., folds)
    split_folds = copy(folds)
    split_folds[2] = 2
    @test_throws r"more than one fold" select_lv(Y, sources; options..., site_groups=groups, folds=split_folds)

    result = select_lv(Y, sources; options..., site_groups=groups, folds)
    @test !result.complete && result.best === nothing
    held = first(only(result.attempts).folds)
    @test held.n_train == 180 && held.n_held == 60
    @test held.groups_train == 30 && held.groups_held == 10
    @test ismissing(held.log_score) && occursin("source diagonals are confounded", held.message)

    aliased = [sources[1], SourceCovariance(K; groups, name=:right, mode=:indep)]
    criteria = select_lv(Y, aliased; ranks=options.ranks, criterion=:bic, site_groups=groups, iterations=0)
    row = only(criteria.attempts)
    @test criteria.best === nothing && row.status === :error
    @test occursin("source diagonals are confounded", row.message)
end

@testset "Structured Gaussian information criteria use observed cells" begin
    values = [sin(i + j/3) + 0.2 * cos(i*j) for i in 1:3, j in 1:12]
    Y = Matrix{Union{Missing,Float64}}(values)
    Y[2, 3] = missing
    Y[:, 7] .= missing
    mask = .!ismissing.(Y)
    units = collect(axes(Y, 2))
    p, n = size(Y)
    K = [0.65^abs(i-j) for i in units, j in units]
    tip = Matrix{Float64}(I, n, n)
    sources = [SourceCovariance(K; groups=units, name=:phy, mode=:indep),
               SourceCovariance(tip; groups=units, name=:tip, mode=:indep)]
    selected = findall(vec(mask))
    trait = mod1.(selected, p)
    unit = cld.(selected, p)
    design = GLLVModels._trait_mean_design(p, n)
    fixed_sd = 0.2
    theta = [0.2, -0.1, 0.3, log(0.6), log(0.4), log(0.5), log(0.3), log(0.7), log(0.8)]
    B = [Diagonal(exp.(2 .* theta[4:6])), Diagonal(exp.(2 .* theta[7:9]))]
    full_covariance = kron(K, B[1]) + kron(tip, B[2]) + fixed_sd^2 * I
    residual = vec(values)[selected] - design[selected, :] * theta[1:p]
    L = cholesky(Symmetric(full_covariance[selected, selected]))
    expected = (length(selected)*log(2pi) + logdet(L) + dot(residual, L \ residual)) / 2
    actual = GLLVModels._masked_rank_gaussian_nll(theta, vec(values)[selected], design[selected, :],
        sources, p, [K[unit, unit], tip[unit, unit]], trait, fixed_sd)
    @test actual ≈ expected atol=1e-12
    for observation_sd in (fixed_sd, nothing)
        point = observation_sd === nothing ? vcat(theta, log(fixed_sd)) : theta
        args = (vec(values)[selected], design[selected, :], sources, p,
                [K[unit, unit], tip[unit, unit]], trait, observation_sd)
        objective(x) = GLLVModels._masked_rank_gaussian_nll(x, args...)
        function gradient(x)
            storage = similar(x)
            GLLVModels._masked_rank_gaussian_fg!(nothing, storage, x, args...)
            return storage
        end
        @test GLLVModels._masked_rank_gaussian_fg!(true, nothing, point, args...) ≈ objective(point) atol=1e-12
        @test gradient(point) ≈ GLLVModels.ForwardDiff.gradient(objective, point) atol=1e-10
        @test GLLVModels._grad_fd_hessian(gradient, point) ≈ GLLVModels.ForwardDiff.hessian(objective, point) atol=2e-5
    end

    ranks = (phy=[0, 1], tip=[0])
    options = (; ranks, criterion=:bic, sigma_eps_fixed=fixed_sd, iterations=0)
    derived = select_lv(Y, sources; options...)
    values[.!mask] .= NaN
    explicit = select_lv(values, sources; mask, options...)
    @test length(explicit.attempts) == 2
    @test derived.best === explicit.best === nothing
    @test derived.observation_mask == explicit.observation_mask == mask
    @test explicit.observation_mask !== mask
    for (a, b) in zip(derived.attempts, explicit.attempts)
        @test a.status === b.status === :nonconverged
        @test a.message == b.message
        @test occursin(string(a.fit.stopping_reason), a.message)
        @test occursin("gradient norm", a.message)
        @test a.loglik == b.loglik
        @test a.nobs == 32
        @test a.bic ≈ -2a.loglik + log(32) * a.npar
        @test a.bic_sites ≈ -2a.loglik + log(11) * a.npar
    end
    aliased = select_lv(Y, sources; ranks, criterion=:bic)
    @test all(row -> row.status == :error && occursin("cannot rule out residual confounding", row.message),
              aliased.attempts)
    pure_latent = SourceCovariance(tip; groups=units, name=:tip, rank=p, unique=false)
    latent_alias = select_lv(Y, [sources[1], pure_latent]; ranks=(phy=[0],), criterion=:bic)
    @test occursin("cannot rule out residual confounding", only(latent_alias.attempts).message)
    disjoint = Matrix{Union{Missing,Float64}}(missing, p, n)
    for j in units
        disjoint[mod1(j, p), j] = sin(j)
    end
    one_loading = SourceCovariance(tip; groups=units, name=:tip, rank=1, unique=false)
    disjoint_alias = select_lv(disjoint, [sources[1], one_loading]; ranks=(phy=[0],), criterion=:bic)
    @test occursin("cannot rule out residual confounding", only(disjoint_alias.attempts).message)
    replicated = repeat(1:6; inner=2)
    replicated_tip = SourceCovariance(Matrix{Float64}(I, 6, 6); groups=replicated,
                                      name=:tip, mode=:indep)
    supported = select_lv(Y, [sources[1], replicated_tip]; ranks=(phy=[0],),
                          criterion=:bic, iterations=0)
    @test only(supported.attempts).status === :nonconverged
    @test isfinite(only(supported.attempts).loglik)
    @test_throws ArgumentError select_lv(Y, sources; ranks, criterion=:blocked_cv)
    @test_throws ArgumentError select_lv(Y, sources; ranks, criterion=:bic, family=GLLVModels.Poisson())
end

@testset "Masked Gaussian blocked scores predict only measured held cells" begin
    G = GLLVModels
    rng = MersenneTwister(33102)
    p, n = 2, 24
    units = 1:n
    folds = repeat(1:2; inner=n ÷ 2)
    K = [0.55^abs(i-j) for i in units, j in units]
    tip = Matrix{Float64}(I, n, n)
    sources = [SourceCovariance(K; groups=units, name=:phy, mode=:indep),
               SourceCovariance(tip; groups=units, name=:tip, mode=:indep)]
    X = hcat(G._trait_mean_design(p,n), repeat(range(-1,1; length=n); inner=p))
    beta = [0.35, -0.12, 0.06]
    sigma = 0.035
    phy_trait = Diagonal([0.035, 0.042].^2)
    tip_trait = Diagonal([0.031, 0.028].^2)
    C = kron(K, phy_trait) + kron(tip, tip_trait) + sigma^2 * I
    Y = reshape(X * beta + cholesky(Symmetric(C)).L * randn(rng, p*n), p, n)
    mask = trues(p,n)
    mask[2,3] = false
    mask[:,13] .= false
    hidden = copy(Y)
    hidden[.!mask] .= NaN
    missing_Y = Matrix{Union{Missing,Float64}}(Y)
    missing_Y[.!mask] .= missing
    ranks = (phy=[0], tip=[0])
    coefficient_names = [:first, :second, :slope]
    options = (; ranks, criterion=:blocked_cv, folds, site_groups=units, X, coefficient_names,
               sigma_eps_fixed=sigma, g_tol=1e-5)
    explicit = select_lv(hidden, sources; options..., mask)
    implicit = select_lv(missing_Y, sources; options...)
    @test explicit.complete && implicit.complete && explicit.best.fit !== nothing
    @test explicit.observation_mask == implicit.observation_mask == mask
    @test explicit.observation_mask !== mask
    @test explicit.attempts == implicit.attempts
    @test explicit.best.fit.parameters == implicit.best.fit.parameters
    @test G.nobs(explicit.best.fit) == count(mask)
    @test G.dof(explicit.best.fit) == length(beta) + 2p
    @test explicit.best.fit.coefficient_names == coefficient_names
    rows = only(explicit.attempts).folds
    @test getproperty.(rows, :n_train) == [22,23]
    @test getproperty.(rows, :n_held) == [23,22]
    @test getproperty.(rows, :groups_held) == [12,11]
    @test all(row -> row.log_score > 0, rows)
    @test explicit.best.blocked_cv ≈ -sum(row.log_score for row in rows)
    logger = Test.TestLogger()
    shortcut = with_logger(logger) do
        fit_gllvm(missing_Y, sources; options...)
    end
    logged = only(filter(log -> haskey(log.kwargs, :selection), logger.logs)).kwargs[:selection]
    @test logged.attempts == explicit.attempts
    @test shortcut.parameters == explicit.best.fit.parameters

    training = findall(!=(1), folds)
    function fit_training(data, measured, candidates, design)
        args = (; X=design, coefficient_names, sigma_eps_fixed=sigma, g_tol=1e-5, iterations=500)
        fit = G._fit_masked_gaussian_rank(data, measured, candidates; args..., optimizer=nothing)
        return fit.converged ? fit : G._fit_masked_gaussian_rank(data, measured, candidates; args..., optimizer=G.Optim.BFGS())
    end
    point(data) = G._structured_masked_gaussian_cv_point(data, mask, X, training, sources, fit_training)
    frozen = point(hidden)
    perturbed = copy(hidden)
    perturbed[1,1] += 0.4
    perturbed[2,3] = Inf
    changed = point(perturbed)
    @test frozen.fit.parameters == changed.fit.parameters
    @test frozen.training_loglik == changed.training_loglik
    @test frozen.held_score == rows[1].log_score
    @test changed.held_score != frozen.held_score
    cells = findall(vec(mask))
    train = findall(in(training), cld.(cells,p))
    held = setdiff(eachindex(cells), train)
    fit = frozen.fit
    joint = (kron(K,fit.trait_covariances[1]) + kron(tip,fit.trait_covariances[2]) + sigma^2 * I)[cells,cells]
    centered = vec(Y)[cells] - X[cells,:] * fit.beta
    cross = joint[held,train]
    conditional_mean = cross * (joint[train,train] \ centered[train])
    conditional_cov = joint[held,held] - cross * (joint[train,train] \ joint[train,held])
    conditional = G._structured_normal_score(conditional_cov, centered[held] - conditional_mean)
    @test frozen.held_score ≈ conditional atol=1e-10

    empty_folds = copy(folds)
    empty_folds[13] = 3
    empty_held = select_lv(hidden, sources; options..., mask, folds=empty_folds)
    empty_row = only(filter(row -> row.fold == 3, only(empty_held.attempts).folds))
    @test !empty_held.complete && empty_held.best === nothing
    @test ismissing(empty_row.log_score) && occursin("no observed held responses", empty_row.message)
    @test empty_row.n_held == empty_row.groups_held == 0
    missing_trait = copy(mask)
    missing_trait[1,training] .= false
    unusable = select_lv(hidden, sources; options..., mask=missing_trait)
    @test !unusable.complete && unusable.best === nothing
    @test occursin("trait 1", first(only(unusable.attempts).folds).message)
    groups = repeat(1:n÷2; inner=2)
    @test_throws r"one measurement column per unit" select_lv(hidden, sources; options..., mask, site_groups=groups)
    repeated = [SourceCovariance(K[1:12,1:12]; groups, name=:phy, mode=:indep)]
    @test_throws r"one measurement column per unit" select_lv(hidden, repeated; options..., mask, ranks=(phy=[0],))

    free = select_lv(hidden, sources[1:1]; options..., mask, ranks=(phy=[0],), sigma_eps_fixed=nothing)
    @test free.complete && free.best.fit !== nothing
    @test free.best.fit.sigma_eps > 0
    @test G.dof(free.best.fit) == length(beta) + p + 1
    aliased = select_lv(hidden, sources; options..., mask, sigma_eps_fixed=nothing)
    @test !aliased.complete && aliased.best === nothing
    @test all(row -> occursin("residual confounding", row.message), only(aliased.attempts).folds)
end

@testset "Quoted named Gaussian kernel ranks agree with the source API" begin
    asset(name) = joinpath(pkgdir(GLLVModels), "docs", "src", "assets",
                          "structured-rank-two-kernel-$name.csv")
    raw, _ = readdlm(asset("responses"), ','; header=true)
    labels = String.(raw[:, 1])
    folds = Int.(raw[:, 2])
    Y = permutedims(map(x -> x == "NA" ? missing : Float64(x), raw[:, 3:end]))
    # Reverse matrix order independently of observation order.
    order = reverse(axes(raw, 1))
    kernels = [(readdlm(asset(name), ',', Float64) + 1e-8I)[order, order]
               for name in ("left", "right")]
    kernel_env = (K1=kernels[1], K2=kernels[2])
    kernel_labels = labels[order]
    groups = collect(order)
    data = (unit=labels,)
    sources = [SourceCovariance(K; groups, name, rank=1, unique=true)
               for (K, name) in zip(kernels, (:ancestry, :habitat))]
    auto = :(y ~ 1 + kernel_latent(unit, K=K1, d="auto", name="ancestry", unique=true) +
                     kernel_latent(unit, K=K2, d="auto", name="habitat", unique=true))
    fixed = :(y ~ 1 + kernel_latent(unit, K=K1, d=1, name="ancestry", unique=true) +
                      kernel_latent(unit, K=K2, d=1, name="habitat", unique=true))
    options = (; folds, criterion=:blocked_cv, ranks=(ancestry=1:2, habitat=[1]),
                sigma_eps_fixed=.25, gaussian_restarts=true, g_tol=1e-5)
    explicit = select_lv(Y, sources; options...)
    formula = with_logger(NullLogger()) do
        gllvm(auto, Y, data; kernel_labels, kernel_env, return_selection=true, options...)
    end
    @test formula.selection.complete
    @test length(formula.selection.attempts) == 2
    @test formula.selection.best.ranks == (ancestry=1, habitat=1)
    @test isequal(formula.selection.attempts, explicit.attempts)
    @test isequal(formula.selection.restart_attempts, explicit.restart_attempts)
    @test formula.fit.parameters == explicit.best.fit.parameters
    fixed_options = (; sigma_eps_fixed=.25, g_tol=1e-5)
    fixed_formula, fixed_sources = with_logger(NullLogger()) do
        (gllvm(fixed, Y, data; kernel_labels, kernel_env, fixed_options...),
         fit_gllvm(Y, sources; ranks=(1, 1), fixed_options...))
    end
    @test fixed_formula.parameters == fixed_sources.parameters
    @test fixed_formula.loglik == fixed_sources.loglik
    complete_y = coalesce.(Y, 0.0)
    complete_formula = gllvm(fixed, complete_y, data;
        kernel_labels, kernel_env, gaussian_restarts=false, fixed_options...)
    complete_sources = fit_gaussian_sources(complete_y; sources, fixed_options...)
    @test complete_formula.parameters == complete_sources.parameters
    @test_throws r"requires automatic kernel ranks" gllvm(fixed, complete_y, data;
        kernel_labels, kernel_env, gaussian_restarts=true, fixed_options...)
    duplicate_name = :(y ~ 1 + kernel_latent(unit, K=K1, name="same") +
                               kernel_latent(unit, K=K2, name="same"))
    @test_throws r"distinct names" gllvm(duplicate_name, Y, data;
        kernel_labels, kernel_env, fixed_options...)
    @test_throws r"cover every observed group" gllvm(auto, Y, data;
        kernel_labels=kernel_labels[1:end-1], kernel_env, options...)
    @test_throws r"positive sigma_eps_fixed" gllvm(auto, Y, data; kernel_labels, kernel_env)
    @test_throws r"requires automatic kernel ranks" gllvm(fixed, Y, data;
        kernel_labels, kernel_env, gaussian_restarts=true, fixed_options...)
    fixed_companion = :(y ~ 1 +
        kernel_latent(unit, K=K1, d="auto", name="ancestry", unique=true) +
        kernel_latent(unit, K=K2, d=1, name="habitat", unique=true))
    companion_options = merge(options, (; ranks=(ancestry=1:2,)))
    companion_explicit = select_lv(Y, sources; companion_options...)
    companion = with_logger(NullLogger()) do
        gllvm(fixed_companion, Y, data; kernel_labels, kernel_env,
              return_selection=true, companion_options...)
    end
    @test companion.selection.complete
    @test companion.selection.best.ranks == (ancestry=1,)
    @test all(row -> keys(row.ranks) == (:ancestry,), companion.selection.attempts)
    @test isequal(companion.selection.attempts, companion_explicit.attempts)
    @test isequal(companion.selection.restart_attempts, companion_explicit.restart_attempts)
    @test companion.fit.parameters == companion_explicit.best.fit.parameters
    @test isequal(map(row -> row.folds, companion.selection.attempts),
                  map(row -> row.folds, formula.selection.attempts))
    fixed_first = :(y ~ 1 +
        kernel_latent(unit, K=K1, d=1, name="ancestry", unique=true) +
        kernel_latent(unit, K=K2, d="auto", name="habitat", unique=true))
    fixed_first_options = merge(options, (; ranks=(habitat=[2],)))
    unequal = with_logger(NullLogger()) do
        gllvm(fixed_first, Y, data; kernel_labels, kernel_env,
              return_selection=true, fixed_first_options...)
    end
    unequal_explicit = select_lv(Y, sources; fixed_first_options...)
    unequal_all_auto = with_logger(NullLogger()) do
        gllvm(auto, Y, data; kernel_labels, kernel_env, return_selection=true,
              merge(options, (; ranks=(ancestry=[1], habitat=[2])))...)
    end
    @test unequal.selection.complete && unequal_all_auto.selection.complete
    @test unequal.selection.best.ranks == (habitat=2,)
    @test isequal(unequal.selection.attempts, unequal_explicit.attempts)
    @test isequal(only(unequal.selection.attempts).folds,
                  only(unequal_all_auto.selection.attempts).folds)
    @test unequal.fit.parameters == unequal_explicit.best.fit.parameters == unequal_all_auto.fit.parameters
    too_many_loadings = SourceCovariance(kernels[1]; groups, name=:ancestry, rank=2, unique=true)
    @test_throws r"rank 2 for ancestry has more free coordinates than covariance entries" select_lv(
        Y[1:3, :], [too_many_loadings, sources[2]];
        merge(options, (; ranks=(habitat=[1],)))...)
    @test_throws ArgumentError select_lv(Y, sources;
        merge(options, (; ranks=(ancestry=[-1],)))...)
end
