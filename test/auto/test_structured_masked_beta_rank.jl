using GLLVModels, LinearAlgebra, Random, Test

@testset "Measured Beta structured rank selection" begin
    G = GLLVModels
    rng = MersenneTwister(48291)
    p, ng = 3, 20
    groups = repeat(1:ng; inner=2)
    n = length(groups)
    folds = repeat(1:2; inner=ng)
    K = [0.72^abs(i-j) for i in 1:ng, j in 1:ng]
    phy = 0.45 .* randn(rng, p, ng) * cholesky(Symmetric(K)).U
    tip = 0.45 .* randn(rng, p, ng)
    eta = [-0.3, 0.2, 0.3] .+ phy[:, groups] .+ tip[:, groups]
    mean = 1 ./ (1 .+ exp.(-eta))
    precision = [18.0, 24.0, 32.0]
    family = G.Beta(12.0, 1.0)
    Y = [rand(rng, G.Beta(mean[i,j] * precision[i], (1 - mean[i,j]) * precision[i]))
         for i in 1:p, j in 1:n]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, ng, ng); groups, name=:tip, mode=:indep)]
    mask = trues(p, n)
    mask[1, 2] = mask[2, 9] = mask[3, 12] = mask[2, 23] = false
    mask[:, end-1:end] .= false
    hidden = copy(Y)
    hidden[.!mask] = repeat([NaN, 0.0, 1.0, -Inf, Inf], 2)
    absent = Matrix{Union{Missing,Float64}}(Y)
    absent[.!mask] .= missing
    design = G._trait_mean_design(p, n)
    options = (; ranks=(phy=[0], tip=[0]), site_groups=groups, family)

    initial = select_lv(hidden, sources; options..., mask, criterion=:bic_sites, iterations=0)
    row = only(initial.attempts)
    @test initial.observation_mask == mask && initial.observation_mask !== mask
    @test row.status === :nonconverged && initial.best === nothing
    @test row.nobs == count(mask) && row.npar == 4p
    @test row.fit.precisions ≈ fill(family.α, p)
    @test row.aic ≈ -2row.loglik + 2row.npar
    @test row.bic ≈ -2row.loglik + log(count(mask)) * row.npar
    @test row.bic_sites ≈ -2row.loglik + log(ng-1) * row.npar
    observed = G._masked_canonical_rank_data(family, hidden, mask)
    D = design[observed.cells, :]
    @test row.fit.beta ≈ D \ (log.(Y[mask]) .- log1p.(-Y[mask])) atol=1e-14

    full = [s.projection * s.covariance * s.projection' for s in sources]
    projected, lift = G._rank_source_span(sources, full, p)
    @test lift !== nothing
    theta = copy(row.fit.parameters)
    theta[end-p+1:end] .= log.(precision)
    function objective(x, gradient, kernels, loading)
        return G._laplace_rank_fg!(true, gradient, x, observed.y, observed.trials, D,
            kernels, sources, p; family, lift=loading, observed)
    end
    gradient = similar(theta)
    direct_gradient = similar(theta)
    gathered_lift = lift[observed.cells, :]
    value = objective(theta, gradient, projected, gathered_lift)
    @test isfinite(value)
    @test objective(theta, direct_gradient, full, nothing) ≈ value atol=1e-9 rtol=0
    @test direct_gradient ≈ gradient atol=1e-8 rtol=0
    for j in eachindex(theta)
        plus, minus = copy(theta), copy(theta)
        plus[j] += 1e-5
        minus[j] -= 1e-5
        expected = (objective(plus, nothing, projected, gathered_lift) -
                    objective(minus, nothing, projected, gathered_lift)) / 2e-5
        @test gradient[j] ≈ expected atol=2e-6 rtol=1e-6
    end

    complete = select_lv(Y, sources; options..., criterion=:bic, iterations=0)
    all_measured = select_lv(Y, sources; options..., criterion=:bic, iterations=0, mask=trues(p, n))
    @test propertynames(complete) == propertynames(all_measured)
    @test only(complete.attempts).fit.parameters == only(all_measured.attempts).fit.parameters
    @test only(complete.attempts).loglik == only(all_measured.attempts).loglik

    cv_options = (; options..., folds, criterion=:blocked_cv)
    blocked = select_lv(hidden, sources; cv_options..., mask)
    @test blocked.complete && blocked.refit_message === nothing && blocked.best.fit.converged
    @test G.nobs(blocked.best.fit) == count(mask)
    @test G.dof(blocked.best.fit) == 4p
    scores = only(blocked.attempts).folds
    @test [(f.n_train, f.n_held, f.groups_train, f.groups_held) for f in scores] ==
          [(53, 57, 9, 10), (57, 53, 10, 9)]
    @test all(f -> f.log_score > 0, scores)
    @test blocked.best.blocked_cv ≈ -sum(f.log_score for f in scores)
    shortcut = @test_logs (:info, r"chose structured ranks") match_mode=:any begin
        fit_gllvm(absent, sources; cv_options...)
    end
    @test shortcut.parameters == blocked.best.fit.parameters

    split = copy(folds)
    split[1] = 2
    @test_throws r"belongs to more than one fold" select_lv(hidden, sources; cv_options..., mask, folds=split)
    @test_throws r"requires site_groups" select_lv(hidden, sources; cv_options..., mask, site_groups=nothing)
    @test_throws r"does not use trial counts" select_lv(hidden, sources; options..., mask, criterion=:aic, N=1)
    for bad in (0.0, 1.0, 0.5e-12, 1-0.5e-12, NaN)
        invalid = copy(hidden)
        invalid[3, 1] = bad
        @test_throws r"Beta rank fitting requires responses" select_lv(invalid, sources; options..., mask, criterion=:aic)
    end

    train = findall(!=(1), folds)
    absent_trait = copy(mask)
    absent_trait[3, train] .= false
    refused = select_lv(Y, sources; cv_options..., mask=absent_trait, iterations=0)
    @test !refused.complete && !refused.provisional && refused.best === nothing
    refusal = first(only(refused.attempts).folds)
    @test ismissing(refusal.log_score) && occursin("trait row 3 has none", refusal.message)
    @test refusal.n_train == count(absent_trait[:,train]) && refusal.n_held == 57
    no_fit = @test_logs (:info, r"no eligible structured rank combination") begin
        fit_gllvm(Y, sources; cv_options..., mask=absent_trait, iterations=0)
    end
    @test no_fit === nothing

    empty = copy(mask)
    empty[:, 1:2] .= false
    three_folds = vcat(fill(1, 2), fill(2, ng-2), fill(3, ng))
    empty_held = select_lv(Y, sources; cv_options..., mask=empty, folds=three_folds, iterations=0)
    empty_fold = first(only(empty_held.attempts).folds)
    @test ismissing(empty_fold.log_score) && occursin("no observed held responses", empty_fold.message)
    @test empty_fold.n_held == empty_fold.groups_held == 0
    @test !empty_held.complete && empty_held.best === nothing
end
