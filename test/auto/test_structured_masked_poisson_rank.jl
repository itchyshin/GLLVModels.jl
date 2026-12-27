using GLLVModels, LinearAlgebra, Test

@testset "Masked canonical Poisson structured ranks" begin
    G = GLLVModels
    Y = [2.0 0 5 2 5 3 2 1 4 3 1 3;
         1.0 2 4 1 2 3 3 4 5 1 2 5;
         3.0 1 2 2 3 1 3 2 1 2 1 4]
    p, n = size(Y)
    groups = 1:n
    folds = repeat(1:2; inner=6)
    K = [0.65^abs(i-j) for i in groups, j in groups]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, n, n); groups, name=:tip, mode=:indep)]
    mask = trues(p, n)
    mask[1, 2] = mask[2, 7] = false
    mask[:, n] .= false
    masked_values = copy(Y)
    masked_values[1, 2] = NaN
    masked_values[2, 7] = -20.0
    masked_values[:, n] .= 1e100
    derived = Matrix{Union{Missing,Float64}}(Y)
    derived[.!mask] .= missing
    opts = (; ranks=(phy=0:1, tip=0:1), criterion=:bic_sites, family=G.Poisson(), site_groups=groups)
    covariate = repeat(collect(range(-1, 1; length=n)); inner=p)
    D = hcat(G._trait_mean_design(p, n), covariate)
    grid = select_lv(masked_values, sources; opts..., mask, X=D, iterations=0)
    @test grid.observation_mask == mask && grid.observation_mask !== mask
    @test getproperty.(grid.attempts, :npar) == [10, 13, 13, 16]
    @test all(row -> row.nobs == count(mask) && row.status === :nonconverged, grid.attempts)
    @test grid.best === nothing
    cells = findall(vec(mask))
    y = vec(Y)[cells]
    design = D[cells, :]
    fit = last(grid.attempts).fit
    @test fit.beta ≈ design \ log.(y .+ 0.5) atol=1e-14
    row = last(grid.attempts)
    @test row.aic ≈ -2row.loglik + 2row.npar
    @test row.bic ≈ -2row.loglik + log(count(mask)) * row.npar
    @test row.bic_sites ≈ -2row.loglik + log(n - 1) * row.npar

    observed = G._masked_poisson_rank_data(masked_values, mask)
    candidate = G._structured_candidate_sources(sources, row.ranks)
    kernels = [s.projection * s.covariance * s.projection' for s in candidate]
    theta = copy(fit.parameters)
    theta[5:7] .= [0.2, 0.1, -0.15]
    theta[11:13] .= [0.3, -0.2, 0.05]
    function objective(t, gradient=nothing)
        return G._laplace_rank_fg!(true, gradient, t, y, ones(length(y)), design, kernels,
                                   candidate, p; observed, allow_roundoff_psd=true)
    end
    gradient = similar(theta)
    value = objective(theta, gradient)
    covariances = G._source_trait_covariances(candidate, p, view(theta, 5:length(theta)))
    full_covariance = sum(kron(K, B) for (K, B) in zip(kernels, covariances))
    reference = G._laplace_rank_point(y, ones(length(y)), design, full_covariance[cells,cells], theta[1:4])
    @test value ≈ -reference atol=1e-10 rtol=0
    for j in eachindex(theta)
        plus, minus = copy(theta), copy(theta)
        plus[j] += 2e-5
        minus[j] -= 2e-5
        @test gradient[j] ≈ (objective(plus) - objective(minus)) / 4e-5 atol=4e-6
    end

    rank_zero = (phy=[0], tip=[0])
    options = (; opts..., criterion=:blocked_cv, ranks=rank_zero, folds, X=D)
    explicit = select_lv(masked_values, sources; options..., mask)
    implicit = select_lv(derived, sources; options...)
    @test explicit.complete && explicit.best.fit !== nothing
    @test implicit.observation_mask == mask
    @test explicit.attempts == implicit.attempts
    @test explicit.best.fit.parameters == implicit.best.fit.parameters
    folds_audit = only(explicit.attempts).folds
    @test getproperty.(folds_audit,:n_train) == [14,17]
    @test getproperty.(folds_audit,:n_held) == [17,14]
    @test getproperty.(folds_audit,:groups_train) == [5,6]
    @test getproperty.(folds_audit,:groups_held) == [6,5]
    @test explicit.best.blocked_cv == -sum(x -> x.log_score, folds_audit)
    shortcut = @test_logs (:info, r"chose structured ranks") begin
        fit_gllvm(masked_values,sources; options..., mask)
    end
    @test shortcut.parameters == explicit.best.fit.parameters

    training = findall(!=(1), folds)
    function fit_train(data, obs_mask, kernels, X)
        return G._fit_laplace_rank_sources(data; sources=kernels, X, mask=obs_mask,
            g_tol=1e-6, iterations=500, warm_optimizer=G.Optim.BFGS(linesearch=G.Optim.LineSearches.HagerZhang()),
            allow_roundoff_psd=true)
    end
    point(data) = G._masked_poisson_cv_point(data, mask, G._masked_poisson_rank_data(data,mask),
                                              D, training, sources, fit_train)
    original = point(Y)
    changed = copy(Y)
    changed[1, 1] += 3
    changed[.!mask] .= NaN
    perturbed = point(changed)
    @test original.fit.parameters == perturbed.fit.parameters
    @test original.training_loglik == perturbed.training_loglik
    @test original.joint_loglik != perturbed.joint_loglik
    @test original.held_score == folds_audit[1].log_score

    bad = copy(Y)
    bad[1, training] .= 0
    failed = select_lv(bad, sources; options..., mask)
    first_fold, second_fold = only(failed.attempts).folds
    @test !failed.complete && failed.best === nothing
    @test ismissing(first_fold.log_score) && isfinite(second_fold.log_score)
    @test occursin("positive observed count", first_fold.message)
    @test (first_fold.n_train,first_fold.n_held) == (14,17)
    failed_shortcut = @test_logs (:info, r"no eligible structured rank combination") begin
        fit_gllvm(bad,sources; options..., mask)
    end
    @test failed_shortcut === nothing

    no_held = copy(mask)
    no_held[:, 1:6] .= false
    unavailable = select_lv(Y, sources; options..., mask=no_held, iterations=0)
    first_fold = only(unavailable.attempts).folds[1]
    @test ismissing(first_fold.log_score) && first_fold.n_held == 0
    @test occursin("no observed held responses", first_fold.message)
    wrong_design = hcat(D, Float64.(vec(.!mask)))
    deficient = select_lv(Y, sources; opts..., mask, X=wrong_design, ranks=rank_zero, iterations=0)
    @test occursin("rank-deficient on the observed cells", only(deficient.attempts).message)
    @test_throws ArgumentError select_lv(masked_values, sources; opts..., ranks=rank_zero, iterations=0)
    @test_throws ArgumentError select_lv(derived, sources; opts..., mask=trues(size(Y)), iterations=0)

    one_unit = copy(mask)
    one_unit[1, 2:end] .= false
    confounded = select_lv(Y, sources; opts..., mask=one_unit, ranks=rank_zero, iterations=0)
    @test occursin("source diagonals are confounded on observed units for trait row 1",
                     only(confounded.attempts).message)
    tied = [SourceCovariance(s.covariance, s.projection; name=s.name, mode=:indep, common=true)
            for s in sources]
    shared = only(select_lv(Y, tied; opts..., mask=one_unit, ranks=rank_zero, iterations=0).attempts)
    @test shared.status === :nonconverged && shared.npar == p + 2

    weak_fold = copy(mask)
    weak_fold[1, 8:n] .= false
    identified_full = select_lv(Y, sources; opts..., mask=weak_fold, ranks=rank_zero, iterations=0)
    @test only(identified_full.attempts).status === :nonconverged
    unidentified_training = select_lv(Y, sources; options..., mask=weak_fold)
    one, two = only(unidentified_training.attempts).folds
    @test unidentified_training.best === nothing
    @test ismissing(one.log_score) && occursin("source diagonals are confounded", one.message)
    @test isfinite(two.log_score)

    theta = [fill(0.2, 7); -60.0; 0.2; 0.2; -90.0]
    release_sources = [first(candidate), last(tied)]
    variance_objective(t) = (exp(2t[8]) - 0.04)^2
    released = G._masked_canonical_boundary_start(variance_objective, theta, variance_objective(theta),
                                                release_sources, 3, 4)
    @test released[8] ≈ log(0.05)
    @test all(i -> i == 8 || released[i] == theta[i], eachindex(theta))
    @test variance_objective(released) < variance_objective(theta)
end

@testset "Masked Poisson variance restart in a two-kernel training fold" begin
    G = GLLVModels
    counts = [3 6 1 7 4; 0 4 2 7 5; 13 4 2 9 4; 21 3 5 15 3; 20 6 4 5 2;
              17 2 9 8 4; 6 5 9 5 8; 5 1 5 10 6; 4 10 4 7 1; 1 6 3 1 10;
              2 5 4 8 3; 5 16 0 4 6; 5 14 7 6 7; 10 6 7 9 5; 7 10 3 6 5]
    units = [1:10; 16:20]
    order = [1:2:20; 2:2:20]
    left = [0.62^abs(i-j) for i in units, j in units] + 1e-8I
    right = [0.41^abs(order[i]-order[j]) for i in units, j in units] + 1e-8I
    Y = permutedims(counts)
    mask = trues(size(Y))
    mask[1,2] = false
    sources = [SourceCovariance(left; groups=eachindex(units), name=:left, mode=:indep),
               SourceCovariance(right; groups=eachindex(units), name=:right, mode=:indep)]
    warm = G.Optim.BFGS(linesearch=G.Optim.LineSearches.HagerZhang())
    fit = G._fit_laplace_rank_sources(Y; sources, mask, warm_optimizer=warm,
                                     g_tol=1e-6, allow_roundoff_psd=true)
    @test fit.converged
    @test fit.gradient_norm <= 1e-6
    @test G.nobs(fit) == 74
    @test G.loglikelihood(fit) ≈ -186.7013227117132 atol=1e-5 rtol=0
end

@testset "Repeated complete Poisson observations keep group folds" begin
    p, n = 3, 12
    Y = [2 + (i + j) % 4 for i in 1:p, j in 1:n]
    groups = repeat(1:6; inner=2)
    folds = repeat(1:2; inner=6)
    K = [0.65^abs(i-j) for i in 1:6, j in 1:6]
    sources = [SourceCovariance(K; groups, name=:left, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name=:right, mode=:indep)]
    options = (; ranks=(left=0:0, right=0:0), criterion=:blocked_cv,
               family=GLLVModels.Poisson(), site_groups=groups, folds, iterations=0)
    complete = select_lv(Y, sources; options...)
    explicit_mask = select_lv(Y, sources; options..., mask=trues(size(Y)))
    @test isequal(complete.attempts, explicit_mask.attempts)
    @test complete.best === nothing
    @test all(f -> f.groups_train == f.groups_held == 3 && f.n_train == f.n_held == 18,
              only(complete.attempts).folds)
    invalid = copy(folds)
    invalid[2] = 2
    @test_throws r"belongs to more than one fold" select_lv(Y, sources;
        merge(options, (; folds=invalid))...)
end
