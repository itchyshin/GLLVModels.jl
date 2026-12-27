using GLLVModels, LinearAlgebra, Test

@testset "Masked canonical Binomial structured ranks" begin
    G = GLLVModels
    family = G.Binomial()
    p, n_groups, n = 3, 10, 20
    groups = repeat(1:n_groups; inner=2)
    folds = repeat(1:2; inner=10)
    N = [9.0 + mod(3j+2t,8) for t in 1:p, j in 1:n]
    Y = [round(N[t,j] * (0.5 + 0.26sin(0.7groups[j] + 0.9t) + 0.04cos(j+t))) for t in 1:p, j in 1:n]
    Y[3,5] = 0.0
    Y[2,10] = N[2,10]
    K = [0.56^abs(i-j) for i in 1:n_groups, j in 1:n_groups]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I,n_groups,n_groups); groups, name=:tip, mode=:indep)]
    mask = trues(p,n)
    mask[1,2] = mask[2,12] = mask[3,7] = false
    mask[:,n-1:n] .= false
    hidden_successes, hidden_trials = copy(Y), copy(N)
    hidden_successes[.!mask] .= NaN
    hidden_trials[.!mask] .= -42.0
    derived = Matrix{Union{Missing,Float64}}(Y)
    derived[.!mask] .= missing
    mixed_trials = Matrix{Union{Missing,Float64}}(N)
    mixed_trials[.!mask] .= missing
    opts = (; ranks=(phy=0:1, tip=0:1), criterion=:bic_sites, family, site_groups=groups)
    covariate = repeat(collect(range(-1,1;length=n)); inner=p)
    D = hcat(G._trait_mean_design(p,n), covariate)
    grid = select_lv(hidden_successes,sources; opts..., mask, N=hidden_trials, X=D, iterations=0)
    @test grid.observation_mask == mask && grid.observation_mask !== mask
    @test grid.observed_trials == sum(N[mask]) && grid.observed_successes == sum(Y[mask])
    @test getproperty.(grid.attempts,:npar) == [10,13,13,16]
    @test all(row -> row.nobs == count(mask) && row.status === :nonconverged,grid.attempts)
    @test grid.best === nothing
    observed = G._masked_canonical_rank_data(family,hidden_successes,mask,hidden_trials)
    design = D[observed.cells,:]
    exact_start = design \ log.((observed.y .+ 0.5) ./ (observed.trials .- observed.y .+ 0.5))
    row = last(grid.attempts)
    @test row.fit.beta ≈ exact_start atol=1e-14
    @test row.aic ≈ -2row.loglik + 2row.npar
    @test row.bic ≈ -2row.loglik + log(count(mask)) * row.npar
    @test row.bic_sites ≈ -2row.loglik + log(n_groups - 1) * row.npar

    candidate = G._structured_candidate_sources(sources,row.ranks)
    kernels = [s.projection * s.covariance * s.projection' for s in candidate]
    theta = copy(row.fit.parameters)
    theta[5:7] .= [0.24,-0.16,0.18]
    theta[11:13] .= [0.30,0.20,-0.15]
    objective(t, gradient=nothing) = G._laplace_rank_fg!(true,gradient,t,observed.y,observed.trials,
        design,kernels,candidate,p; family, observed, allow_roundoff_psd=true)
    analytic = similar(theta)
    value = objective(theta,analytic)
    B = G._source_trait_covariances(candidate,p,view(theta,5:length(theta)))
    full_cov = sum(kron(K,b) for (K,b) in zip(kernels,B))
    selected_cov = full_cov[observed.cells,observed.cells]
    known = G._laplace_rank_point(observed.y,observed.trials,design,selected_cov,theta[1:4];
                                  family,allow_roundoff_psd=true)
    @test value ≈ -known atol=1e-9 rtol=0
    for j in eachindex(theta)
        plus,minus = copy(theta),copy(theta)
        plus[j] += 2e-5
        minus[j] -= 2e-5
        @test analytic[j] ≈ (objective(plus)-objective(minus))/4e-5 atol=4e-6
    end

    rank_zero = (phy=[0],tip=[0])
    options = (; opts..., ranks=rank_zero, criterion=:blocked_cv, folds, X=D)
    explicit = select_lv(hidden_successes,sources; options..., mask, N=hidden_trials)
    implicit = select_lv(derived,sources; options..., N=mixed_trials)
    @test explicit.complete && explicit.best.fit !== nothing
    @test implicit.observation_mask == mask
    @test explicit.attempts == implicit.attempts
    @test explicit.best.fit.parameters == implicit.best.fit.parameters
    fold_rows = only(explicit.attempts).folds
    for r in fold_rows
        train = folds .!= r.fold
        held = .!train
        mtrain, mheld = mask[:,train], mask[:,held]
        @test (r.n_train,r.n_held) == (count(mtrain),count(mheld))
        @test (r.trials_train,r.trials_held) == (sum(N[:,train][mtrain]),sum(N[:,held][mheld]))
        @test (r.successes_train,r.successes_held) == (sum(Y[:,train][mtrain]),sum(Y[:,held][mheld]))
    end
    @test (fold_rows[1].groups_train, fold_rows[1].groups_held) == (4,5)
    shortcut = @test_logs (:info, r"chose structured ranks") match_mode=:any begin
        fit_gllvm(derived,sources; options..., N=mixed_trials)
    end
    @test shortcut.parameters == explicit.best.fit.parameters

    training = findall(!=(1), folds)
    function train(data, denom, obs_mask, kernels, X)
        return G._fit_laplace_rank_sources(data; sources=kernels, X, N=denom, mask=obs_mask, family,
            g_tol=1e-6, iterations=500, warm_optimizer=G.Optim.BFGS(linesearch=G.Optim.LineSearches.HagerZhang()),
            allow_roundoff_psd=true)
    end
    function point(y, nn)
        obs = G._masked_canonical_rank_data(family,y,mask,nn)
        return G._masked_canonical_cv_point(family,y,nn,mask,obs,D,training,sources,train)
    end
    original = point(Y,N)
    shifted = copy(Y)
    shifted[1,1] += 1
    shifted[.!mask] .= NaN
    denom_shifted = copy(N)
    denom_shifted[1,1] += 2
    denom_shifted[.!mask] .= NaN
    for alternate in (point(shifted,N),point(Y,denom_shifted))
        @test alternate.fit.parameters == original.fit.parameters
        @test alternate.training_loglik == original.training_loglik
        @test alternate.held_score != original.held_score
    end
    @test original.held_score == fold_rows[1].log_score

    no_successes = copy(Y)
    no_successes[1,training] .= 0
    failed = select_lv(no_successes,sources; options..., mask, N)
    one,two = only(failed.attempts).folds
    @test failed.best === nothing && !failed.complete
    @test ismissing(one.log_score) && isfinite(two.log_score)
    @test occursin("observed success and failure",one.message)
    @test (one.trials_train,one.trials_held) == (fold_rows[1].trials_train,fold_rows[1].trials_held)
    failed_fit = @test_logs (:info,r"no eligible structured rank combination") begin
        fit_gllvm(no_successes,sources; options..., mask, N)
    end
    @test failed_fit === nothing

    empty_held = copy(mask)
    empty_held[:, folds .== 1] .= false
    empty_fit = select_lv(Y,sources; options..., mask=empty_held, N, iterations=0)
    empty_fold = only(empty_fit.attempts).folds[1]
    @test empty_fit.best === nothing && empty_fold.n_held == empty_fold.trials_held == 0
    @test occursin("no observed held responses", empty_fold.message)

    split = copy(folds)
    split[1] = 2
    @test_throws r"belongs to more than one fold" select_lv(Y,sources; options..., mask, N, folds=split)
    bad_trials = copy(mixed_trials)
    bad_trials[1,1] = missing
    @test_throws r"positive exactly representable integer trials" select_lv(derived,sources; opts...,N=bad_trials)
    mixed_layout = copy(N)
    mixed_layout[1,1] = 1
    @test_throws r"all single trials or all grouped trials" select_lv(Y,sources;opts...,mask,N=mixed_layout)
    @test_throws r"supports LogitLink, ProbitLink or CLogLogLink" select_lv(Y,sources;opts...,mask,N,link=LogLink())
    @test_throws r"finite observed responses" select_lv(hidden_successes,sources;opts...,N)
end

@testset "Single-trial masked Binomial uses the same observed path" begin
    G = GLLVModels
    p, n_groups, n = 3, 12, 24
    groups = repeat(1:n_groups; inner=2)
    Y = Float64[sin(1.63j+0.73t)>0 for t in 1:p,j in 1:n]
    mask = trues(p,n)
    mask[1,3]=mask[2,13]=mask[3,18]=false
    N = ones(p,n)
    N[.!mask] .= NaN
    K = [0.57^abs(i-j) for i in 1:n_groups, j in 1:n_groups]
    sources = [SourceCovariance(K;groups,name=:phy,mode=:indep),
        SourceCovariance(Matrix{Float64}(I,n_groups,n_groups);groups,name=:tip,mode=:indep)]
    folds = repeat(1:2;inner=12)
    opts = (; family=G.Binomial(), ranks=(phy=[0],tip=[0]), criterion=:blocked_cv, mask,
              site_groups=groups, folds)
    stressed = select_lv(Y,sources;opts...)
    stressed_explicit = select_lv(Y,sources;opts...,N)
    @test isequal(stressed.attempts, stressed_explicit.attempts)
    @test !stressed.complete && stressed.best === nothing
    @test occursin("Bernoulli latent link-scale SD reached 8", only(stressed.attempts).folds[2].message)

    # Each repeated group has both outcomes at every trait before masking.
    balanced = Float64[isodd(j+t) for t in 1:p,j in 1:n]
    implicit = select_lv(balanced,sources;opts...)
    explicit = select_lv(balanced,sources;opts...,N)
    @test implicit.complete && implicit.best.fit !== nothing
    @test implicit.attempts == explicit.attempts
    @test implicit.observed_trials == count(mask)
    @test all(r -> r.n_train == r.trials_train && r.n_held == r.trials_held, only(implicit.attempts).folds)
end
