using DelimitedFiles, GLLVModels, LinearAlgebra, Test

@testset "structured beta-binomial trials and signed-curvature gradients" begin
    G = GLLVModels
    Y = [0 2 3 0 2 3 1 4; 8 4 5 5 4 7 3 9; 7 10 5 8 12 10 7 5]
    p, n = size(Y)
    N = [12 + mod(t+i, 4) for t in 1:p, i in 1:n]
    groups = repeat(1:4; inner=2)
    family = BetaBinom(4.0)
    phy = SourceCovariance([0.7^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep)
    tip = SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)
    sources = [phy, tip]
    design = G._trait_mean_design(p, n)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    reduced, lift = G._rank_source_span(sources, projected, p)
    θ = G._laplace_rank_start(Y, design, sources; family, N)
    θ[1] = 5.0
    shaped = G._source_trait_covariances(sources, p, θ[p+1:end-p])
    covariance = sum(kron(K, B) for (K, B) in zip(reduced, shaped))
    point = G._dispersed_rank_mode_value(family, vec(Y), vec(N), design, covariance,
                                         θ[1:p], θ[end-p+1:end], lift)
    @test point !== nothing
    @test any(<(0), point.weight)
    floored = cholesky(Symmetric(I + point.loading' * (max.(point.weight, 1e-8) .* point.loading)))
    @test abs(logdet(floored) - logdet(point.curvature)) > 0.01

    fg(x, gradient=nothing) = G._laplace_rank_fg!(true, gradient, x, vec(Y), vec(N),
        design, reduced, sources, p; family, lift)
    gradient = similar(θ)
    @test isfinite(fg(θ, gradient))
    for i in eachindex(θ)
        step = zeros(length(θ))
        step[i] = 2e-5
        @test gradient[i] ≈ (fg(θ+step) - fg(θ-step)) / 4e-5 atol=6e-6 rtol=6e-6
    end

    mask = trues(size(Y))
    mask[2, 1] = mask[1, 3] = mask[3, 8] = false
    obs = G._masked_canonical_rank_data(family, Y, mask, N)
    masked_design, masked_lift = design[obs.cells, :], lift[obs.cells, :]
    θ[end-p+1:end] .= log.([4.0, 8.0, 2.0])
    masked_point = G._dispersed_rank_mode_value(family, obs.y, obs.trials, masked_design, covariance,
        θ[1:p], θ[end-p+1:end], masked_lift; traits=obs.traits)
    @test masked_point !== nothing
    @test masked_point.precisions ≈ [4.0, 8.0, 2.0][obs.traits]
    @test any(<(0), masked_point.weight)

    masked_fg(x, grad, kernels=reduced, loading=masked_lift) = G._laplace_rank_fg!(true, grad, x,
        obs.y, obs.trials, masked_design, kernels, sources, p; family, lift=loading, observed=obs)
    objective = masked_fg(θ, gradient)
    @test objective ≈ -masked_point.value atol=1e-9 rtol=0
    full_gradient = similar(θ)
    @test masked_fg(θ, full_gradient, projected, nothing) ≈ objective atol=1e-9 rtol=0
    @test full_gradient ≈ gradient atol=1e-8 rtol=0
    for i in eachindex(θ)
        step = zeros(length(θ))
        step[i] = 2e-5
        @test gradient[i] ≈ (masked_fg(θ+step, nothing) - masked_fg(θ-step, nothing)) / 4e-5 atol=6e-6 rtol=6e-6
    end

    model = select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic, family, N, iterations=0)
    candidate = only(model.attempts)
    @test candidate.nobs == length(Y)
    @test candidate.npar == 5p
    @test candidate.status === :nonconverged
    @test model.best === nothing
    @test G._betabinomial_rank_diagnostic((; precisions=[9999.0, 3.0, 2.0]), p) === nothing
    @test occursin("binomial-limit", G._betabinomial_rank_diagnostic((; precisions=[1e4, 3.0, 2.0]), p))
    @test_throws ArgumentError select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic, family)
    @test_throws ArgumentError select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic,
                                         family, N=ones(Int, p, n))
end

@testset "beta-binomial blocked eligibility and trial data" begin
    Y = [1 2 3 0 2 3 1 4; 8 4 5 5 4 7 3 9; 7 10 5 8 12 10 7 5]
    N = [12 + mod(t+i, 4) for t in 1:3, i in 1:8]
    groups = repeat(1:4; inner=2)
    folds = repeat(1:2; inner=4)
    family = BetaBinom(4.0)
    ranks = (phy=[0], tip=[1])
    sources = [SourceCovariance([0.7^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)]
    options = (; family, ranks, criterion=:blocked_cv, site_groups=groups, iterations=0)
    @test_throws ArgumentError select_lv(Y, sources; family, ranks, criterion=:blocked_cv, N, folds)
    @test_throws ArgumentError select_lv(Y, sources; options..., N, folds=repeat(1:2, 4))
    @test_throws ArgumentError select_lv(Y, sources; options..., folds)
    @test_throws ArgumentError select_lv(Y, sources; options..., N=N[:, 2:end], folds)
    @test_throws ArgumentError select_lv(Y, sources; options..., N=ones(Int, size(Y)), folds)
    invalid = copy(Y)
    invalid[1, 1] = N[1, 1] + 1
    @test_throws ArgumentError select_lv(invalid, sources; options..., N, folds)
    masked = Matrix{Union{Missing,Int}}(Y)
    masked[1, 1] = missing
    selected = select_lv(masked, sources; options..., N, folds)
    @test !selected.observation_mask[1, 1]
    @test selected.observed_trials == sum(N) - N[1, 1]
    one_group = select_lv(Y, sources; options..., N, folds=repeat([1, 2, 2, 2]; inner=2))
    @test occursin("at least two groups", only(one_group.attempts).folds[2].message)
    @test !one_group.complete && one_group.best === nothing

    no_events = copy(Y)
    no_events[1, 5:8] .= 0
    no_events[2, 5:8] .= N[2, 5:8]
    failed = select_lv(no_events, sources; options..., N, folds)
    @test occursin("both successes and failures", only(failed.attempts).folds[1].message)
    @test !failed.complete && failed.best === nothing
    no_events[1, :] .= 0
    all_failed = select_lv(no_events, sources; options..., N, folds)
    @test all(row -> ismissing(row.log_score) && occursin("both successes and failures", row.message),
              only(all_failed.attempts).folds)
    @test all_failed.best === nothing
    @test_throws ArgumentError select_lv(no_events, sources; family, N, ranks, criterion=:bic)
end

@testset "beta-binomial ranks for two crossed sources" begin
    assets = joinpath(pkgdir(GLLVModels), "docs", "src", "assets")
    data, _ = readdlm(joinpath(assets, "rank-crossed-betabinomial.csv"), ','; header=true)
    left, right = Int.(data[:, 2]), Int.(data[:, 3])
    Y = permutedims(Int.(data[:, 4:end]))
    N = fill(24, size(Y))
    sources = [SourceCovariance(readdlm(joinpath(assets, "rank-crossed-$name.csv"), ',', Float64) + 1e-8I;
                                groups, name, rank=1, unique=true)
               for (groups, name) in ((left, :left), (right, :right))]
    options = (; ranks=(left=[0], right=0:1), family=BetaBinom(5.0), N)
    bic = select_lv(Y, sources; options..., criterion=:bic)
    @test bic.complete && bic.best.ranks == (left=0, right=0)
    @test [row.npar for row in bic.attempts] == [20, 25]
    @test all(row -> row.nobs == 100, bic.attempts)
    for (groups, nfolds) in ((left, 10), (right, 8))
        cv = select_lv(Y, sources; options..., criterion=:blocked_cv, folds=groups, site_groups=groups)
        held = [fold for row in cv.attempts for fold in row.folds]
        @test cv.complete && cv.best.ranks == (left=0, right=0)
        @test length(held) == nfolds
        @test all(fold -> isfinite(fold.log_score), held)
    end
end
