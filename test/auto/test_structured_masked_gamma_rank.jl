using GLLVModels, LinearAlgebra, Random, Test

@testset "Masked Gamma structured gradients and blocked ranks" begin
    G = GLLVModels
    rng = MersenneTwister(924511)
    p, ng = 3, 16
    groups = repeat(1:ng; inner=2)
    n = length(groups)
    folds = repeat(1:2; inner=ng)
    K = [0.6^abs(i-j) for i in 1:ng, j in 1:ng]
    phy = 0.65 .* randn(rng, p, ng) * cholesky(Symmetric(K)).U
    tip = 0.5 .* randn(rng, p, ng)
    means = exp.([0.1, 0.4, 0.7] .+ phy[:, groups] .+ tip[:, groups])
    shapes = [3.5, 5.0, 8.0]
    Y = [rand(rng, G.Gamma(shapes[i], means[i,j]/shapes[i])) for i in 1:p, j in 1:n]
    family = G.Gamma(2.0, 1.0)
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, ng, ng); groups, name=:tip, mode=:indep)]
    mask = trues(p, n)
    mask[1, 2] = mask[2, 9] = mask[3, 5] = mask[2, 23] = false
    mask[:, end-1:end] .= false
    hidden = copy(Y)
    hidden[.!mask] = repeat([NaN, -8.0, 0.0, Inf, -Inf], 2)
    absent = Matrix{Union{Missing,Float64}}(Y)
    absent[.!mask] .= missing
    design = hcat(G._trait_mean_design(p, n), repeat(range(-1, 1; length=n); inner=p))
    options = (; ranks=(phy=[0], tip=[1]), site_groups=groups, family)

    initial = select_lv(hidden, sources; options..., mask, X=design, criterion=:bic_sites, iterations=0)
    row = only(initial.attempts)
    @test initial.observation_mask == mask && initial.observation_mask !== mask
    @test row.status === :nonconverged && initial.best === nothing
    @test row.nobs == count(mask) && row.npar == 16
    @test row.fit.shapes == fill(family.α, p)
    @test row.aic ≈ -2row.loglik + 2row.npar
    @test row.bic ≈ -2row.loglik + log(count(mask))*row.npar
    @test row.bic_sites ≈ -2row.loglik + log(ng-1)*row.npar
    observed = G._masked_canonical_rank_data(family, hidden, mask)
    D = design[observed.cells, :]
    @test row.fit.beta ≈ D \ log.(Y[mask]) atol=1e-14

    candidates = G._structured_candidate_sources(sources, row.ranks)
    full = [s.projection * s.covariance * s.projection' for s in candidates]
    projected, lift = G._rank_source_span(candidates, full, p)
    @test lift !== nothing
    theta = copy(row.fit.parameters)
    q = size(D, 2)
    theta[q+p+1:q+2p] .= [0.22, -0.08, 0.13]
    theta[end-p+1:end] .= log.(shapes)
    log_shapes = view(theta, length(theta)-p+1:length(theta))
    B = G._source_trait_covariances(candidates, p, view(theta, q+1:length(theta)-p))
    covariance = G._masked_canonical_rank_covariance(full, B, observed)
    point = G._masked_dispersed_rank_point(family, observed.y, observed.trials, D, covariance,
                                          theta[1:q], log_shapes, nothing, observed.traits)
    @test point !== nothing
    @test point.shapes ≈ shapes[observed.traits]
    @test point.weight ≈ point.shapes .* observed.y ./ point.mean
    @test norm(point.weight - point.shapes, Inf) > 0.1

    function objective(x, gradient, kernels, loading)
        return G._laplace_rank_fg!(true, gradient, x, observed.y, observed.trials, D,
            kernels, candidates, p; family, lift=loading, observed)
    end
    gradient = similar(theta)
    direct_gradient = similar(theta)
    reduced_lift = lift[observed.cells, :]
    value = objective(theta, gradient, projected, reduced_lift)
    @test value ≈ -point.value atol=1e-9 rtol=0
    @test objective(theta, direct_gradient, full, nothing) ≈ value atol=1e-9 rtol=0
    @test direct_gradient ≈ gradient atol=1e-8 rtol=0
    for j in eachindex(theta)
        plus, minus = copy(theta), copy(theta)
        plus[j] += 2e-5
        minus[j] -= 2e-5
        expected = (objective(plus, nothing, projected, reduced_lift) -
                    objective(minus, nothing, projected, reduced_lift)) / 4e-5
        @test gradient[j] ≈ expected atol=5e-6 rtol=0
    end

    complete = select_lv(Y, sources; options..., criterion=:bic, iterations=0)
    all_measured = select_lv(Y, sources; options..., criterion=:bic, iterations=0, mask=trues(p, n))
    @test propertynames(complete) == propertynames(all_measured)
    @test only(complete.attempts).fit.parameters == only(all_measured.attempts).fit.parameters
    @test only(complete.attempts).loglik == only(all_measured.attempts).loglik

    cv_options = (; options..., ranks=(phy=[0], tip=[0]), folds, criterion=:blocked_cv)
    blocked = select_lv(hidden, sources; cv_options..., mask)
    @test blocked.complete && blocked.refit_message === nothing && blocked.best.fit.converged
    @test G.nobs(blocked.best.fit) == count(mask)
    @test G.dof(blocked.best.fit) == 12
    @test all(x -> 1e-6 < x < 1e5, blocked.best.fit.shapes)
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
    altered[1, 1] *= 1.6
    shifted = held_point(altered)
    @test frozen.fit.parameters == shifted.fit.parameters
    @test frozen.training_loglik == shifted.training_loglik
    @test frozen.held_score == rows[1].log_score
    @test frozen.held_score != shifted.held_score

    absent_trait = copy(mask)
    absent_trait[3, train] .= false
    refused = select_lv(hidden, sources; cv_options..., mask=absent_trait, iterations=0)
    @test !refused.complete && !refused.provisional && refused.best === nothing
    refusal = first(only(refused.attempts).folds)
    @test ismissing(refusal.log_score) && occursin("trait row 3 has none", refusal.message)
    @test refusal.n_train == count(absent_trait[:,train]) && refusal.n_held == 45
    no_fit = @test_logs (:info, r"no eligible structured rank combination") begin
        fit_gllvm(hidden, sources; cv_options..., mask=absent_trait, iterations=0)
    end
    @test no_fit === nothing

    empty = copy(mask)
    empty[:, 1:2] .= false
    three_folds = vcat(fill(1, 2), fill(2, ng-2), fill(3, ng))
    empty_held = select_lv(hidden, sources; cv_options..., mask=empty, folds=three_folds, iterations=0)
    empty_fold = first(only(empty_held.attempts).folds)
    @test ismissing(empty_fold.log_score) && occursin("no observed held responses", empty_fold.message)
    @test empty_fold.n_held == empty_fold.groups_held == 0
    @test !empty_held.complete && empty_held.best === nothing

    few_groups = mask .& reshape(in.(groups, Ref([2, 9])), 1, :)
    limited = select_lv(Y, sources; cv_options..., mask=few_groups, iterations=0)
    limited_scores = only(limited.attempts).folds
    @test all(f -> f.groups_train == 1 && occursin("at least two observed groups", f.message), limited_scores)
    @test limited.best === nothing

    split = copy(folds)
    split[1] = 2
    @test_throws r"belongs to more than one fold" select_lv(hidden, sources; cv_options..., mask, folds=split)
    @test_throws r"requires site_groups" select_lv(hidden, sources; cv_options..., mask, site_groups=nothing)
    @test_throws r"does not use trial counts" select_lv(hidden, sources; options..., mask, criterion=:aic, N=1)
    for bad in (Inf, NaN, 0.0, -1.0)
        invalid = copy(hidden)
        invalid[3, 1] = bad
        @test_throws r"positive finite responses" select_lv(invalid, sources; options..., mask, criterion=:aic)
    end
    too_small = BigFloat.(Y)
    too_small[3, 1] = big"1e-400"
    @test_throws r"representable as Float64" select_lv(too_small, sources; options..., mask, criterion=:aic)

    # The source kernels differ between two groups. Omit one of those
    # groups for a single trait and their diagonals become confounded there.
    K_alias = Matrix{Float64}(I, ng, ng)
    K_alias[1, 2] = K_alias[2, 1] = 0.2
    aliased_sources = [SourceCovariance(K_alias; groups, name=:phy, mode=:indep), sources[2]]
    alias_mask = copy(mask)
    alias_mask[1, groups .== 2] .= false
    aliased = select_lv(Y, aliased_sources; options..., mask=alias_mask, criterion=:aic)
    @test aliased.best === nothing
    @test occursin("source diagonals are confounded on observed units for trait row 1", only(aliased.attempts).message)

    boundary = deepcopy(blocked.best.fit)
    boundary.shapes[1] = 1e-6
    boundary.shapes[3] = 1e5
    @test occursin("trait rows 1, 3", G._masked_canonical_rank_diagnostic(boundary, family, Y, observed,
                                                                        sources, base_design; predictive=true))
end

@testset "Masked Gamma held log density can be positive" begin
    G = GLLVModels
    Y = [0.21 0.27 0.25 0.20 0.24 0.25;
         0.31 0.45 0.38 0.41 0.31 0.56]
    mask = trues(size(Y))
    mask[2, 5:6] .= false
    mask[1, 6] = false
    family = G.Gamma(2.0, 1.0)
    design = G._trait_mean_design(size(Y)...)
    source = SourceCovariance(Matrix{Float64}(I, 6, 6); groups=1:6, name=:tip, mode=:indep)
    beta, shapes = log.([0.24, 0.4]), [6.0, 5.0]
    B = Matrix(Diagonal([1e-10, 1e-10]))
    training = collect(1:4)
    train_cov = kron(Matrix{Float64}(I, 4, 4), B)
    train = G._dispersed_rank_mode_value(family, vec(Y[:,training]), ones(8), design[1:8, :],
                                         train_cov, beta, log.(shapes), nothing)
    function fitted(data, _, measured, restricted, train_design)
        @test all(measured) && data == Y[:,training]
        diagnostic = NamedTuple[(; start_kind=:initial)]
        return G.LaplaceRankSourcesFit(beta, [B], zeros(6), train.value, 8, true, 0.0, 1, diagnostic,
                                       Float64[], shapes)
    end
    observed = G._masked_canonical_rank_data(family, Y, mask)
    score = G._masked_canonical_cv_point(family, Y, nothing, mask, observed, design, training, [source], fitted)
    @test score.held_score ≈ G.logpdf(G.Gamma(shapes[1], exp(beta[1])/shapes[1]), Y[1,5]) atol=1e-9 rtol=0
    @test score.held_score > 0
end
