using GLLVModels, LinearAlgebra, Logging, Random, Test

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
