using GLLVModels, LinearAlgebra, Test

@testset "Measured beta-binomial structured ranks" begin
    G = GLLVModels
    p, ng = 3, 20
    groups = repeat(1:ng; inner=2)
    n = length(groups)
    folds = repeat(1:2; inner=ng)
    K = [0.72^abs(i-j) for i in 1:ng, j in 1:ng]
    N = [16 + mod(3j+2t, 8) for t in 1:p, j in 1:n]
    # Freeze the seed 48291 draw from Julia 1.13.5 and Distributions 0.25.136.
    # On Julia 1.10 the seeded generator produces a fold at the binomial limit.
    Y = [
        8 2 6 14 9 7 8 10 11 10 4 4 3 10 2 10 5 8 9 6 7 2 13 9 6 11 2 18 6 4 5 11 16 9 10 9 12 11 6 8
        10 7 10 5 18 9 12 15 16 9 10 3 16 20 13 13 13 9 8 8 11 8 8 9 15 10 17 10 11 17 5 2 10 8 5 5 8 5 12 11
        6 11 19 11 0 5 7 13 8 10 17 16 5 12 16 18 12 12 7 5 9 11 1 5 4 3 8 5 13 5 15 17 6 9 14 4 11 8 3 5
    ]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, ng, ng); groups, name=:tip, mode=:indep)]
    mask = trues(p, n)
    mask[1, 2] = mask[2, 9] = mask[3, 12] = mask[2, 23] = false
    mask[:, end-1:end] .= false
    hidden_Y, hidden_N = Float64.(Y), Float64.(N)
    hidden_Y[.!mask] .= Inf
    hidden_N[.!mask] .= -99
    absent_Y, absent_N = Matrix{Union{Missing,Int}}(Y), Matrix{Union{Missing,Int}}(N)
    for (i, cell) in enumerate(findall(.!mask))
        if isodd(i)
            absent_Y[cell] = missing
            absent_N[cell] = -99
        else
            absent_N[cell] = missing
            absent_Y[cell] = 999
        end
    end
    family = BetaBinom(4.0)
    options = (; ranks=(phy=[0], tip=[0]), site_groups=groups, family)

    initial = select_lv(hidden_Y, sources; options..., criterion=:bic_sites, N=hidden_N, mask, iterations=0)
    implicit = select_lv(absent_Y, sources; options..., criterion=:bic_sites, N=absent_N, iterations=0)
    row = only(initial.attempts)
    implicit_row = only(implicit.attempts)
    metrics = (:status, :message, :loglik, :nobs, :npar, :aic, :bic, :bic_sites)
    @test initial.observation_mask == implicit.observation_mask == mask
    @test initial.observation_mask !== mask
    @test row[metrics] == implicit_row[metrics]
    @test row.fit.parameters == implicit_row.fit.parameters
    @test row.status === :nonconverged && initial.best === nothing
    @test row.nobs == count(mask) && row.npar == 4p
    @test initial.observed_trials == implicit.observed_trials == sum(N[mask])
    @test initial.observed_successes == implicit.observed_successes == sum(Y[mask])
    @test row.aic ≈ -2row.loglik + 2row.npar
    @test row.bic ≈ -2row.loglik + log(count(mask)) * row.npar
    @test row.bic_sites ≈ -2row.loglik + log(ng-1) * row.npar
    @test row.fit.precisions ≈ fill(family.φ, p)
    design = G._trait_mean_design(p, n)
    measured = G._masked_canonical_rank_data(family, Y, mask, N)
    @test measured.y == Y[mask] && measured.trials == N[mask]
    @test measured.y[findfirst(==(LinearIndices(Y)[3, 5]), measured.cells)] == 0
    @test row.fit.beta ≈ design[measured.cells, :] \
        log.((Y[mask] .+ 0.5) ./ (N[mask] .- Y[mask] .+ 0.5)) atol=1e-14

    complete = select_lv(Y, sources; options..., N, criterion=:bic, iterations=0)
    all_measured = select_lv(Y, sources; options..., N=Matrix{Union{Missing,Int}}(N),
        mask=trues(p, n), criterion=:bic, iterations=0)
    @test propertynames(complete) == propertynames(all_measured)
    @test only(complete.attempts)[metrics] == only(all_measured.attempts)[metrics]
    @test only(complete.attempts).fit.parameters == only(all_measured.attempts).fit.parameters

    cv_options = (; options..., folds, criterion=:blocked_cv)
    blocked = select_lv(hidden_Y, sources; cv_options..., N=hidden_N, mask)
    @test blocked.complete && blocked.refit_message === nothing && blocked.best.fit.converged
    @test G.nobs(blocked.best.fit) == count(mask)
    @test G.dof(blocked.best.fit) == 4p
    scores = only(blocked.attempts).folds
    @test [(f.n_train, f.n_held, f.groups_train, f.groups_held) for f in scores] ==
          [(53, 57, 9, 10), (57, 53, 10, 9)]
    @test all(f -> isfinite(f.log_score) && f.log_score <= 0, scores)
    @test blocked.best.blocked_cv ≈ -sum(f.log_score for f in scores)
    for r in scores
        train = folds .!= r.fold
        held = .!train
        @test (r.trials_train, r.trials_held) == (sum(N[:, train][mask[:, train]]), sum(N[:, held][mask[:, held]]))
        @test (r.successes_train, r.successes_held) == (sum(Y[:, train][mask[:, train]]), sum(Y[:, held][mask[:, held]]))
    end
    shortcut = @test_logs (:info, r"chose structured ranks") match_mode=:any begin
        fit_gllvm(absent_Y, sources; cv_options..., N=absent_N)
    end
    @test shortcut.parameters == blocked.best.fit.parameters

    warm = G.Optim.BFGS(linesearch=G.Optim.LineSearches.HagerZhang())
    training = findall(!=(1), folds)
    fit_train(data, trials, observed, candidate, X) = G._fit_laplace_rank_sources(data;
        sources=candidate, X, N=trials, mask=observed, family, g_tol=1e-6, warm_optimizer=warm,
        allow_roundoff_psd=true, beta_predictive=true)
    point(data, trials) = G._masked_canonical_cv_point(family, data, trials, mask,
        G._masked_canonical_rank_data(family, data, mask, trials), design, training, sources, fit_train)
    original = point(Y, N)
    held_Y, held_N = copy(Y), copy(N)
    held_Y[1, 1] = iszero(Y[1, 1]) ? 1 : Y[1, 1] - 1
    held_N[1, 1] += 3
    for alternate in (point(held_Y, N), point(Y, held_N))
        @test alternate.fit.parameters == original.fit.parameters
        @test alternate.training_loglik == original.training_loglik
        @test alternate.held_score != original.held_score
    end
    @test original.held_score == scores[1].log_score

    insufficient = copy(N)
    insufficient[1, 1] = 1
    @test_throws r"at least two exactly representable integer trials" select_lv(Y, sources; cv_options..., mask, N=insufficient)
    @test_throws r"requires a matching trial-count matrix" select_lv(Y, sources; cv_options..., mask)
    missing_trials = copy(mask)
    missing_trials[findfirst(ismissing, absent_N)] = true
    @test_throws r"integer trials in observed cells" select_lv(Y, sources; cv_options..., N=absent_N, mask=missing_trials)
    @test_throws r"mask.*marks.*observed" select_lv(absent_Y, sources; cv_options..., N, mask=trues(p, n))
    split = copy(folds)
    split[1] = 2
    @test_throws r"belongs to more than one fold" select_lv(Y, sources; cv_options..., N, mask, folds=split)

    no_events = copy(Y)
    no_events[1, training] .= 0
    no_events[2, training] .= N[2, training]
    failed = select_lv(no_events, sources; cv_options..., N, mask)
    refusal = first(only(failed.attempts).folds)
    @test !failed.complete && !failed.provisional && failed.best === nothing
    @test ismissing(refusal.log_score) && occursin("observed success and failure", refusal.message)
    @test isfinite(last(only(failed.attempts).folds).log_score)
    @test refusal.trials_train == scores[1].trials_train && refusal.successes_train == sum(no_events[:, training][mask[:, training]])
    @test_throws r"observed success and failure" select_lv(no_events[:, training],
        G._structured_training_sources(sources, training); ranks=options.ranks, family,
        criterion=:bic_sites, site_groups=groups[training], mask=mask[:, training], N=N[:, training])

    empty = copy(mask)
    empty[:, folds .== 1] .= false
    empty_held = select_lv(Y, sources; cv_options..., mask=empty, N, iterations=0)
    score = first(only(empty_held.attempts).folds)
    @test ismissing(score.log_score) && occursin("no observed held responses", score.message)
    @test score.n_held == score.groups_held == score.trials_held == score.successes_held == 0
    @test !empty_held.complete && empty_held.best === nothing
end
