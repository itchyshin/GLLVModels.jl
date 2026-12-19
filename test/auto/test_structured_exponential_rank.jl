using GLLVModels, LinearAlgebra, Random, Test

@testset "Exponential structured ranks" begin
    G = GLLVModels
    rng = MersenneTwister(41024)
    p, ng = 2, 18
    groups = repeat(1:ng; inner=2)
    n = length(groups)
    K = [0.7^abs(i-j) for i in 1:ng, j in 1:ng]
    phy = 0.5 .* randn(rng, p, ng) * cholesky(Symmetric(K)).U
    tip = 0.6 .* randn(rng, p, ng)
    mean = exp.([0.1, 0.3] .+ phy[:, groups] .+ tip[:, groups])
    Y = [rand(rng, G.Exponential(mean[i,j])) for i in 1:p, j in 1:n]
    family = G.Exponential()
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, ng, ng); groups, name=:tip, mode=:indep)]
    mask = trues(p, n)
    mask[1, 2] = mask[2, 9] = mask[1, 17] = mask[2, 31] = false
    hidden = copy(Y)
    hidden[.!mask] = [NaN, -1.0, 0.0, Inf]
    options = (; ranks=(phy=[0], tip=[0]), family, site_groups=groups)

    design = G._trait_mean_design(p, n)
    stationary = select_lv(hidden, sources; options..., mask, criterion=:bic_sites, iterations=0)
    row = only(stationary.attempts)
    @test stationary.observation_mask == mask
    @test row.status === :nonconverged && stationary.best === nothing
    @test row.nobs == count(mask)
    @test row.npar == 3p
    @test isempty(row.fit.shapes)
    @test row.fit.beta ≈ design[vec(mask), :] \ log.(Y[mask]) atol=1e-14
    @test row.bic ≈ -2row.loglik + log(count(mask)) * row.npar
    @test row.bic_sites ≈ -2row.loglik + log(ng) * row.npar

    observed = G._masked_canonical_rank_data(family, hidden, mask)
    D = design[observed.cells, :]
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    reduced, full_lift = G._rank_source_span(sources, projected, p)
    @test full_lift !== nothing
    lifted = full_lift[observed.cells, :]
    theta = row.fit.parameters
    beta = theta[1:p]
    B = G._source_trait_covariances(sources, p, theta[p+1:end])
    V = G._masked_canonical_rank_covariance(projected, B, observed)
    point = G._exponential_rank_mode_value(observed.y, D, V, beta, nothing; allow_roundoff_psd=true)
    @test point.weight ≈ observed.y ./ point.mean
    @test norm(point.weight .- 1, Inf) > 0.1
    gamma = G._dispersed_rank_mode_value(G.Gamma(1.0, 1.0), observed.y, observed.trials,
        D, V, beta, zeros(p), nothing; traits=observed.traits, allow_roundoff_psd=true)
    @test point.value ≈ gamma.value atol=1e-10 rtol=0

    objective(x, gradient, kernels=reduced, lift=lifted) =
        G._laplace_rank_fg!(true, gradient, x, observed.y, observed.trials, D, kernels,
            sources, p; family, lift, observed, allow_roundoff_psd=true)
    gradient = similar(theta)
    dense_gradient = similar(theta)
    value = objective(theta, gradient)
    @test value ≈ -row.loglik atol=1e-10 rtol=0
    @test objective(theta, dense_gradient, projected, nothing) ≈ value atol=1e-10 rtol=0
    @test dense_gradient ≈ gradient atol=1e-9 rtol=0
    for j in eachindex(theta)
        plus, minus = copy(theta), copy(theta)
        plus[j] += 2e-5
        minus[j] -= 2e-5
        finite_difference = (objective(plus, nothing) - objective(minus, nothing)) / 4e-5
        @test gradient[j] ≈ finite_difference atol=1e-6 rtol=0
    end

    for invalid in (0.0, -1.0, NaN, Inf, -Inf)
        bad = copy(Y)
        bad[1, 1] = invalid
        @test_throws ArgumentError select_lv(bad, sources; options..., criterion=:aic)
        @test_throws ArgumentError select_lv(bad, sources; options..., mask, criterion=:aic)
    end
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:aic, N=ones(size(Y)))
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:aic, link=G.IdentityLink())
    explicit_link = select_lv(hidden, sources; options..., mask, criterion=:bic_sites,
                              link=G.LogLink(), iterations=0)
    @test only(explicit_link.attempts).fit.parameters == theta

    folds = repeat(1:2; inner=ng)
    blocked = (; options..., criterion=:blocked_cv, folds)
    complete = select_lv(Y, sources; blocked...)
    @test complete.complete && complete.refit_message === nothing
    @test G.nobs(complete.best.fit) == length(Y) && G.dof(complete.best.fit) == 3p
    @test [(r.n_train, r.n_held, r.groups_train, r.groups_held) for r in only(complete.attempts).folds] ==
          fill((36, 36, 9, 9), 2)
    scaled = Y ./ 100
    absent = Matrix{Union{Missing,Float64}}(scaled)
    absent[.!mask] .= missing
    measured = select_lv(absent, sources; blocked...)
    @test measured.complete && measured.refit_message === nothing
    @test G.nobs(measured.best.fit) == count(mask) && G.dof(measured.best.fit) == 3p
    scores = only(measured.attempts).folds
    @test [(r.n_train, r.n_held, r.groups_train, r.groups_held) for r in scores] ==
          [(35, 33, 9, 9), (33, 35, 9, 9)]
    @test all(r -> isfinite(r.log_score) && r.log_score > 0, scores)
    shortcut = @test_logs (:info, r"chose structured ranks") match_mode=:any begin
        fit_gllvm(scaled, sources; blocked..., mask)
    end
    @test shortcut.parameters == measured.best.fit.parameters

    training = findall(!=(1), folds)
    fits = NamedTuple[]
    warm = G.Optim.BFGS(linesearch=G.Optim.LineSearches.HagerZhang())
    function capture_train(Y_train, N_train, mask_train, candidate, D_train)
        fit = G._fit_laplace_rank_sources(Y_train; sources=candidate, X=D_train,
            family, N=N_train, mask=mask_train, g_tol=1e-6, iterations=500,
            warm_optimizer=warm, allow_roundoff_psd=true)
        push!(fits, (; fit.parameters, fit.loglik))
        return fit
    end
    function held_point(data)
        obs = G._masked_canonical_rank_data(family, data, mask)
        return G._masked_canonical_cv_point(family, data, nothing, mask, obs, design,
                                            training, sources, capture_train).held_score
    end
    altered = copy(scaled)
    altered[1, 1] *= 3
    @test held_point(scaled) == first(scores).log_score
    @test held_point(altered) != first(scores).log_score
    @test first(fits) == last(fits)

    incomplete = copy(mask)
    incomplete[2, folds .== 1] .= false
    withheld = select_lv(Y, sources; blocked..., mask=incomplete)
    @test !withheld.complete && withheld.best === nothing
    failed = last(only(withheld.attempts).folds)
    @test ismissing(failed.log_score) && occursin("trait row 2 has none", failed.message)
    missing_fit = @test_logs (:info, r"no eligible structured rank") begin
        fit_gllvm(Y, sources; blocked..., mask=incomplete)
    end
    @test missing_fit === nothing
end
