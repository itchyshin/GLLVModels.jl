using GLLVModels, LinearAlgebra, Random, Test

@testset "Replicated NB1 masked fixed point uses signed observed curvature" begin
    G = GLLVModels
    units = repeat(1:3; inner=4)
    traits = repeat(1:2; outer=6)
    K = [0.7^abs(i-j) for i in 1:3, j in 1:3]
    phy = [0.24 -0.09; -0.09 0.31]
    tip = [0.14 0.03; 0.03 0.16]
    cov = K[units,units] .* phy[traits,traits] + (units .== units') .* tip[traits,traits]
    design = G._trait_mean_design(2,6)
    beta = log.([0.15,0.8])
    log_dispersion = log.([3.5,0.7])
    cells = [1,3,6,11]
    y = [3.,0.,0.,9.]
    family = G.NB1()
    function point(keep, count=y; b=beta, d=log_dispersion)
        cs = cells[keep]
        return G._dispersed_rank_mode_value(family, count[keep], ones(length(keep)), design[cs,:],
            cov[cs,cs], b, d, nothing; traits=traits[cs], allow_roundoff_psd=true)
    end
    train = point(1:3)
    joint = point(1:4)
    @test joint.dispersion ≈ [3.5,3.5,0.7,3.5]
    @test minimum(joint.weight) ≈ -0.0742334231598687 atol=1e-10 rtol=0
    @test train.value ≈ -5.53592174558463 atol=1e-10 rtol=0
    @test joint.value ≈ -12.7204939350495 atol=1e-10 rtol=0
    @test joint.value - train.value ≈ -7.18457218946489 atol=1e-10 rtol=0
    changed = [3.,0.,0.,1.]
    @test point(1:3,changed).value == train.value
    @test point(1:4,changed).value ≈ -8.73618848302556 atol=1e-10 rtol=0
    @test point(1:4; d=reverse(log_dispersion)).value ≈ -15.8645030897364 atol=1e-10 rtol=0

    # A derivative check at an endpoint with a negative cell weight.
    sensitivities = G._dispersed_rank_gradient(family, joint, y, ones(4), nothing)
    expected = vcat(design[cells,:]' * sensitivities.mean_score,
                    [sum(sensitivities.log_dispersion_gradient[traits[cells] .== j]) for j in 1:2])
    theta = vcat(beta,log_dispersion)
    value(t) = point(1:4; b=t[1:2], d=t[3:4]).value
    for j in eachindex(theta)
        plus,minus = copy(theta),copy(theta)
        plus[j] += 2e-5
        minus[j] -= 2e-5
        @test expected[j] ≈ (value(plus)-value(minus))/4e-5 atol=5e-6
    end
end

@testset "Masked replicated NB1 structured ranks and blocked scores" begin
    G = GLLVModels
    p, ng = 3, 20
    np = 2ng
    rng = MersenneTwister(222161)
    groups = repeat(1:ng; inner=2)
    folds = repeat(1:2; inner=ng)
    K = [0.58^abs(i-j) for i in 1:ng, j in 1:ng]
    means = exp.([1.1,1.4,1.7] .+ 0.25 * randn(rng,p,ng))
    dispersions = [2.6,3.3,4.0]
    Y = Float64[rand(rng,G.NegativeBinomial(means[t,g]/dispersions[t], inv(1+dispersions[t]))) for t in 1:p, g in groups]
    family = G.NB1(1.4)
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I,ng,ng); groups, name=:tip, mode=:indep)]
    mask = trues(p,np)
    mask[1,2] = mask[2,11] = mask[3,27] = false
    mask[:,np-1:np] .= false
    hidden = copy(Y)
    hidden[.!mask] .= NaN
    hidden[1,2] = -80
    hidden[2,11] = Inf
    derived = Matrix{Union{Missing,Float64}}(Y)
    derived[.!mask] .= missing
    opts = (; family, site_groups=groups, ranks=(phy=0:1,tip=0:1), criterion=:bic_sites)
    D = hcat(G._trait_mean_design(p,np), repeat(collect(range(-1,1; length=np)); inner=p))
    initial = select_lv(hidden,sources; opts..., mask, X=D, iterations=0)
    @test initial.observation_mask == mask && initial.observation_mask !== mask
    @test getproperty.(initial.attempts,:npar) == [13,16,16,19]
    @test all(r -> r.nobs == count(mask) && r.status === :nonconverged, initial.attempts)
    @test initial.best === nothing
    candidate = last(initial.attempts)
    @test candidate.bic ≈ -2candidate.loglik + log(count(mask)) * candidate.npar
    @test candidate.bic_sites ≈ -2candidate.loglik + log(ng-1) * candidate.npar
    observed = G._masked_canonical_rank_data(family,hidden,mask)
    design = D[observed.cells,:]
    @test candidate.fit.beta ≈ design \ log.(observed.y .+ 0.5) atol=1e-14
    @test candidate.fit.nb1_dispersion == ones(p)

    selected_sources = G._structured_candidate_sources(sources,candidate.ranks)
    full_projected = [s.projection * s.covariance * s.projection' for s in selected_sources]
    projected,lift = G._rank_source_span(selected_sources,full_projected,p)
    @test size(lift,2) == p*ng
    lift = lift[observed.cells,:]
    theta = copy(candidate.fit.parameters)
    theta[5:7] .= [0.2,0.05,-0.19]
    theta[11:13] .= [0.23,-0.12,0.05]
    theta[end-2:end] .= log.(dispersions)
    function objective(t, gradient=nothing)
        return G._laplace_rank_fg!(true,gradient,t,observed.y,observed.trials,design,projected,
                                    selected_sources,p; family, lift, observed)
    end
    gradient = similar(theta)
    value = objective(theta,gradient)
    B = G._source_trait_covariances(selected_sources,p,view(theta,5:length(theta)-p))
    C_full = sum(kron(K,b) for (K,b) in zip(full_projected,B))
    C_obs = C_full[observed.cells,observed.cells]
    @test rank(C_obs) < length(observed.cells)
    reference = G._dispersed_rank_mode_value(family,observed.y,observed.trials,design,C_obs,theta[1:4],
        theta[end-2:end],nothing; allow_roundoff_psd=true, traits=observed.traits)
    @test value ≈ -reference.value atol=1e-9 rtol=0
    for j in eachindex(theta)
        plus,minus = copy(theta),copy(theta)
        plus[j] += 2e-5
        minus[j] -= 2e-5
        @test gradient[j] ≈ (objective(plus) - objective(minus)) / 4e-5 atol=5e-6
    end

    options = (; opts..., ranks=(phy=[0],tip=[0]), criterion=:blocked_cv, folds)
    direct = select_lv(hidden,sources; options...,mask)
    by_missing = select_lv(derived,sources; options...)
    @test direct.complete && direct.best.fit !== nothing
    @test direct.attempts == by_missing.attempts
    @test direct.best.fit.parameters == by_missing.best.fit.parameters
    @test all(x -> 1e-6 < x < 1e4, direct.best.fit.nb1_dispersion)
    fold_rows = only(direct.attempts).folds
    @test (fold_rows[1].groups_train,fold_rows[1].groups_held) == (9,10)
    @test (fold_rows[1].n_train,fold_rows[1].n_held) == (53,58)
    shortcut = @test_logs (:info,r"chose structured ranks") match_mode=:any begin
        fit_gllvm(derived,sources; options...)
    end
    @test shortcut.parameters == direct.best.fit.parameters

    training = findall(!=(1),folds)
    base_design = G._trait_mean_design(p,np)
    function fit_training(data, _, obs_mask, candidate, X)
        return G._fit_laplace_rank_sources(data; sources=candidate, X, family, mask=obs_mask, g_tol=1e-6,
            warm_optimizer=G.Optim.BFGS(linesearch=G.Optim.LineSearches.HagerZhang()), allow_roundoff_psd=true)
    end
    function held_point(data)
        obs = G._masked_canonical_rank_data(family,data,mask)
        return G._masked_canonical_cv_point(family,data,nothing,mask,obs,base_design,training,sources,fit_training)
    end
    frozen = held_point(Y)
    changed = copy(hidden)
    changed[1,1] += 3
    perturbed = held_point(changed)
    @test frozen.fit.parameters == perturbed.fit.parameters
    @test frozen.fit.nb1_dispersion == perturbed.fit.nb1_dispersion
    @test frozen.training_loglik == perturbed.training_loglik
    @test frozen.held_score != perturbed.held_score
    @test frozen.held_score == fold_rows[1].log_score
    @test G.nobs(frozen.fit) == fold_rows[1].n_train

    unsupported = copy(Y)
    unsupported[1,training] .= 0
    declined = select_lv(unsupported,sources; options...,mask)
    f1,f2 = only(declined.attempts).folds
    @test !declined.complete && declined.best === nothing
    @test ismissing(f1.log_score) && isfinite(f2.log_score)
    @test occursin("positive observed count",f1.message)
    @test (f1.n_train,f1.n_held) == (53,58)
    unavailable = @test_logs (:info,r"no eligible structured rank combination") begin
        fit_gllvm(unsupported,sources; options...,mask)
    end
    @test unavailable === nothing

    empty_mask = copy(mask)
    empty_mask[:,1:2] .= false
    three_folds = vcat(fill(1,2),fill(2,ng-2),fill(3,ng))
    empty_held = select_lv(Y,sources; options...,mask=empty_mask,folds=three_folds)
    empty_fold = first(only(empty_held.attempts).folds)
    @test !empty_held.complete && empty_held.best === nothing
    @test ismissing(empty_fold.log_score) && occursin("no observed held responses",empty_fold.message)
    @test (empty_fold.n_held,empty_fold.groups_held) == (0,0)

    split = copy(folds); split[1] = 2
    @test_throws r"belongs to more than one fold" select_lv(Y,sources; options...,mask,folds=split)
    @test_throws r"finite observed responses" select_lv(hidden,sources; opts...)
    @test_throws r"does not use trial counts" select_lv(Y,sources; opts...,mask,N=ones(size(Y)))
    boundary = deepcopy(direct.best.fit)
    boundary.nb1_dispersion[1] = 1e4
    @test occursin("extreme-overdispersion",G._masked_canonical_rank_diagnostic(boundary,family,Y,observed,sources,base_design))
    boundary.nb1_dispersion[1] = 1e-6
    @test occursin("Poisson-limit",G._masked_canonical_rank_diagnostic(boundary,family,Y,observed,sources,
                                                                      base_design;predictive=true))
end
