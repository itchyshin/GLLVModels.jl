using GLLVModels, LinearAlgebra, Random, Test

@testset "Measured mixed rank objective and public whole-group comparison" begin
    G = GLLVModels
    rng = MersenneTwister(22451)
    p, ng = 3, 16
    groups = repeat(1:ng; inner=2)
    n = length(groups)
    folds = repeat(1:2; inner=ng)
    K = [0.6^abs(i-j) for i in 1:ng, j in 1:ng]
    phy = 0.55 .* randn(rng, p, ng) * cholesky(Symmetric(K)).U
    tip = 0.45 .* randn(rng, p, ng)
    eta = [-0.7, 0.35, 1.15] .+ phy[:, groups] .+ tip[:, groups]
    Y = vcat(eta[1:2, :] + 0.3 .* randn(rng, 2, n), reshape(rand.(Ref(rng), G.Poisson.(exp.(eta[3, :]))), 1, :))
    families = [G.Normal(), G.Normal(), G.Poisson()]
    family = G._mixed_rank_response(families, p)
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, ng, ng); groups, name=:tip, mode=:indep)]
    mask = trues(p, n)
    mask[1, 2] = mask[2, 9] = mask[3, 5] = mask[2, 23] = false
    mask[:, end-1:end] .= false
    hidden = copy(Y)
    hidden[.!mask] = repeat([NaN, -8.0, 1.5, Inf, -Inf], 2)
    absent = Matrix{Union{Missing,Float64}}(Y)
    absent[.!mask] .= missing
    design = hcat(G._trait_mean_design(p, n), repeat(collect(range(-1, 1; length=n)); inner=p))
    options = (; ranks=(phy=[0], tip=[1]), site_groups=groups, family=families)

    initial = select_lv(hidden, sources; options..., mask, X=design, criterion=:bic_sites, iterations=0)
    row = only(initial.attempts)
    @test initial.observation_mask == mask && initial.observation_mask !== mask
    @test row.status === :nonconverged && initial.best === nothing
    @test row.nobs == count(mask) && row.npar == 14
    @test row.fit.gaussian_sd == 0.5
    @test row.aic ≈ -2row.loglik + 2row.npar
    @test row.bic ≈ -2row.loglik + log(count(mask)) * row.npar
    @test row.bic_sites ≈ -2row.loglik + log(ng-1) * row.npar
    observed = G._masked_canonical_rank_data(family, hidden, mask)
    @test observed.gaussian == [trait <= 2 for trait in observed.traits]
    transformed = [trait <= 2 ? value : log(value + 0.5) for (value, trait) in zip(observed.y, observed.traits)]
    D = design[observed.cells, :]
    @test row.fit.beta ≈ D \ transformed atol=1e-14

    # Differentiate all coordinates on the irregular mask, both with and
    # without the replicated source-span lift.
    candidates = G._structured_candidate_sources(sources, row.ranks)
    full = [s.projection * s.covariance * s.projection' for s in candidates]
    projected, lift = G._rank_source_span(candidates, full, p)
    @test lift !== nothing
    theta = copy(row.fit.parameters)
    q = size(D, 2)
    theta[q+p+1:q+2p] .= [0.2, -0.04, 0.13]
    theta[end] = log(0.37)
    function objective(x, gradient, kernels, loading)
        return G._laplace_rank_fg!(true, gradient, x, observed.y, observed.trials, D,
            kernels, candidates, p; family, lift=loading, observed)
    end
    gradient = similar(theta)
    direct_gradient = similar(theta)
    reduced_lift = lift[observed.cells, :]
    value = objective(theta, gradient, projected, reduced_lift)
    @test isfinite(value)
    @test objective(theta, direct_gradient, full, nothing) ≈ value atol=1e-9 rtol=0
    @test direct_gradient ≈ gradient atol=1e-9 rtol=0
    for j in eachindex(theta)
        plus, minus = copy(theta), copy(theta)
        plus[j] += 2e-5
        minus[j] -= 2e-5
        expected = (objective(plus, nothing, projected, reduced_lift) -
                    objective(minus, nothing, projected, reduced_lift)) / 4e-5
        @test gradient[j] ≈ expected atol=5e-6 rtol=0
    end

    cv_options = (; options..., ranks=(phy=[0], tip=[0]), folds, criterion=:blocked_cv)
    blocked = select_lv(hidden, sources; cv_options..., mask)
    @test blocked.complete && blocked.refit_message === nothing && blocked.best.fit.converged
    @test G.nobs(blocked.best.fit) == count(mask)
    @test G.dof(blocked.best.fit) == 10
    @test blocked.best.fit.gaussian_sd > 0
    rows = only(blocked.attempts).folds
    @test [(r.n_train, r.n_held, r.groups_train, r.groups_held) for r in rows] ==
          [(41, 45, 7, 8), (45, 41, 8, 7)]
    @test blocked.best.blocked_cv ≈ -sum(r.log_score for r in rows)
    by_missing = select_lv(absent, sources; cv_options...)
    @test by_missing.attempts == blocked.attempts
    @test by_missing.best.fit.parameters == blocked.best.fit.parameters
    shortcut = @test_logs (:info, r"chose structured ranks") match_mode=:any begin
        fit_gllvm(absent, sources; cv_options...)
    end
    @test shortcut.parameters == blocked.best.fit.parameters

    train = findall(!=(1), folds)
    base_design = G._trait_mean_design(p, n)
    function fit_training(data, _, obs_mask, candidate, X)
        return G._fit_laplace_rank_sources(data; sources=candidate, X, family, mask=obs_mask, g_tol=1e-6,
            warm_optimizer=G.Optim.BFGS(linesearch=G.Optim.LineSearches.HagerZhang()), allow_roundoff_psd=true)
    end
    function held_point(data)
        obs = G._masked_canonical_rank_data(family, data, mask)
        return G._masked_canonical_cv_point(family, data, nothing, mask, obs, base_design, train, sources, fit_training)
    end
    frozen = held_point(hidden)
    altered = copy(hidden)
    altered[1, 1] -= 1
    altered[3, 1] += 2
    shifted = held_point(altered)
    @test frozen.fit.parameters == shifted.fit.parameters
    @test frozen.training_loglik == shifted.training_loglik
    @test frozen.held_score == rows[1].log_score
    @test frozen.held_score != shifted.held_score

    unsupported = copy(hidden)
    unsupported[3, train] .= 0
    refused = select_lv(unsupported, sources; cv_options..., mask, iterations=0)
    @test !refused.complete && !refused.provisional && refused.best === nothing
    refusal = first(only(refused.attempts).folds)
    @test ismissing(refusal.log_score) && occursin("positive observed count in each Poisson trait", refusal.message)
    @test (refusal.n_train, refusal.n_held) == (41, 45)
    @test fit_gllvm(unsupported, sources; cv_options..., mask, iterations=0) === nothing

    empty = copy(mask)
    empty[:, 1:2] .= false
    three_folds = vcat(fill(1, 2), fill(2, ng-2), fill(3, ng))
    empty_held = select_lv(hidden, sources; cv_options..., mask=empty, folds=three_folds, iterations=0)
    empty_fold = first(only(empty_held.attempts).folds)
    @test ismissing(empty_fold.log_score) && occursin("no observed held responses", empty_fold.message)
    @test empty_fold.n_held == empty_fold.groups_held == 0
    @test !empty_held.complete && empty_held.best === nothing

    split = copy(folds)
    split[1] = 2
    @test_throws r"belongs to more than one fold" select_lv(hidden, sources; cv_options..., mask, folds=split)
    @test_throws r"requires site_groups" select_lv(hidden, sources; cv_options..., mask, site_groups=nothing)
    @test_throws r"does not use trial counts" select_lv(hidden, sources; options..., mask, criterion=:aic, N=1)
    @test_throws r"estimated Gaussian residual SD" select_lv(hidden, sources; options..., mask, criterion=:aic,
                                                          sigma_eps_fixed=0.3)
    for bad in (Inf, NaN, -1.0, 0.5, 1e18)
        invalid = copy(hidden)
        invalid[3, 1] = bad
        @test_throws ArgumentError select_lv(invalid, sources; options..., mask, criterion=:aic)
    end
    invalid = copy(hidden)
    invalid[1, 1] = Inf
    @test_throws ArgumentError select_lv(invalid, sources; options..., mask, criterion=:aic)

    # The group source has repeated columns in the data, but the observed
    # Gaussian cells here have one measurement per group.
    alias_mask = trues(p, n)
    alias_mask[1:2, 2:2:end] .= false
    aliased = select_lv(Y, sources; options..., mask=alias_mask, criterion=:aic)
    @test aliased.best === nothing
    @test occursin("residual variance is aliased", only(aliased.attempts).message)
    alias_mask[1, 2] = true
    identifiable = select_lv(Y, sources; options..., mask=alias_mask, criterion=:aic, iterations=0)
    @test only(identifiable.attempts).status === :nonconverged
end

@testset "Measured mixed held scores follow the observed response types" begin
    G = GLLVModels
    groups = repeat(1:3; inner=2)
    Y = [0.18 0.22 0.21 0.17 0.2 0.2;
         1.0  2.0  0.0  1.0  4.0 8.0]
    mask = trues(size(Y))
    mask[2, 5:6] .= false
    mask[1, 6] = false
    family = G._mixed_rank_response([G.Normal(), G.Poisson()], 2)
    design = G._trait_mean_design(size(Y)...)
    source = SourceCovariance(Matrix{Float64}(I, 3, 3); groups, name=:tip, mode=:indep)
    beta, sigma = [0.2, 0.1], 0.15
    B = Matrix(Diagonal([0.001, 0.03]))
    training = collect(1:4)
    train_cov = kron(source.projection[training, :] * source.projection[training, :]', B)
    train = G._dispersed_rank_mode_value(family, vec(Y[:, training]), ones(8), design[1:8, :],
                                        train_cov, beta, [log(sigma)], nothing)
    function fitted(data, _, measured, restricted, train_design)
        @test all(measured) && data == Y[:, training]
        diagnostic = NamedTuple[(; start_kind=:initial)]
        return G.LaplaceRankSourcesFit(beta, [B], zeros(5), train.value, 8, true, 0.0, 1, diagnostic,
            Float64[], Float64[], Float64[], Float64[], sigma)
    end
    observed = G._masked_canonical_rank_data(family, Y, mask)
    score = G._masked_canonical_cv_point(family, Y, nothing, mask, observed, design, training, [source], fitted)
    @test score.held_score ≈ G.logpdf(G.Normal(beta[1], sqrt(sigma^2 + B[1,1])), Y[1,5]) atol=1e-10 rtol=0
    @test score.held_score > 0

    # The same fitted mixture can have a fold with only a measured count.
    count_mask = trues(size(Y))
    count_mask[1, 5:6] .= false
    count_mask[2, 6] = false
    counts = G._masked_canonical_rank_data(family, Y, count_mask)
    count_score = G._masked_canonical_cv_point(family, Y, nothing, count_mask, counts,
                                                design, training, [source], fitted)
    reference = G._laplace_rank_point([Y[2, 5]], ones(1), ones(1, 1),
                                      fill(B[2, 2], 1, 1), [beta[2]])
    @test count_score.held_score ≈ reference atol=1e-10 rtol=0
    @test count_score.held_score < 0

    # A positive score is eligible only for the fold with an observed density.
    held_traits(obs) = obs.traits[obs.units .> last(training)]
    @test G._check_mixed_rank_held_score(family, score.held_score, "mixed",
                                         held_traits(observed)) === nothing
    @test_throws r"held log probability must be finite and nonpositive" G._check_mixed_rank_held_score(
        family, score.held_score, "mixed", held_traits(counts))
    all_discrete = G._mixed_rank_response([G.Poisson(), G.Bernoulli()], 2)
    @test_throws r"held log probability must be finite and nonpositive" G._check_mixed_rank_held_score(
        all_discrete, score.held_score, "mixed")
end
