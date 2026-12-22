using DelimitedFiles
using GLLVModels
using LinearAlgebra
using Test

@testset "structured NB1 mean-dependent size and log-dispersion gradient" begin
    G = GLLVModels
    Y = [0 1 3 4 2 1 5 17; 2 4 3 5 1 8 2 4; 5 3 1 0 3 1 2 8]
    p, n = size(Y)
    groups = repeat(1:4; inner=2)
    family = G.NB1()
    phy = SourceCovariance([0.7^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep)
    tip = SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)
    sources = [phy, tip]
    design = G._trait_mean_design(p, n)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    reduced, lift = G._rank_source_span(sources, projected, p)
    θ = G._laplace_rank_start(Y, design, sources; family)
    trials = ones(length(Y))
    fg(x, gradient=nothing) = G._laplace_rank_fg!(true, gradient, x, vec(Y), trials,
        design, reduced, sources, p; family, lift)
    gradient = similar(θ)
    @test isfinite(fg(θ, gradient))
    for i in eachindex(θ)
        step = zeros(length(θ))
        step[i] = 2e-5
        @test gradient[i] ≈ (fg(θ+step) - fg(θ-step)) / 4e-5 atol=6e-6 rtol=6e-6
    end

    selected = select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic, family, iterations=0)
    row = only(selected.attempts)
    @test row.status === :nonconverged
    @test row.nobs == length(Y) && row.npar == 5p
    @test row.fit.nb1_dispersion == ones(p)
    @test selected.best === nothing
    @test isempty(row.fit.sizes)
    @test isnothing(G._nb1_rank_diagnostic((; nb1_dispersion=[1.0, 2.0, 3.0]), p))
    @test occursin("Poisson-limit", G._nb1_rank_diagnostic((; nb1_dispersion=[1e-6, 2.0, 3.0]), p))
    @test occursin("extreme-overdispersion", G._nb1_rank_diagnostic((; nb1_dispersion=[1e4, 2.0, 3.0]), p))

    # Above the short recurrence limit, the scaled harmonic sums must
    # retain accuracy even when the Poisson-limit size is large.
    for size in (0.25, 20.0, 2e6), count in (33, 80, 250), power in 1:3
        harmonic = G._rank_rising_harmonics(size, count)[power] * size^power
        expected = sum(k -> (size / (size + k))^power, 0:(count-1))
        @test harmonic ≈ expected atol=1e-7 rtol=1e-9
    end
end

@testset "NB1 blocked fold eligibility" begin
    family = GLLVModels.NB1()
    Y = [0 1 3 4 2 1 5 17; 2 4 3 5 1 8 2 4; 5 3 1 0 3 1 2 8]
    groups = repeat(1:4; inner=2)
    folds = repeat(1:2; inner=4)
    K = [0.7^abs(i-j) for i in 1:4, j in 1:4]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)]
    ranks = (phy=[0], tip=[1])
    options = (; ranks, family, criterion=:blocked_cv, site_groups=groups, iterations=0)
    @test_throws ArgumentError select_lv(Y, sources; ranks, family, folds, criterion=:blocked_cv)
    @test_throws ArgumentError select_lv(Y, sources; options..., folds=repeat(1:2, 4))
    @test_throws ArgumentError select_lv(Y, sources; options..., folds, N=ones(Int, size(Y)))
    masked = Matrix{Union{Missing,Int}}(Y)
    masked[1, 1] = missing
    masked_result = select_lv(masked, sources; options..., folds)
    masked_folds = only(masked_result.attempts).folds
    @test [(row.n_train, row.n_held) for row in masked_folds] == [(12, 11), (11, 12)]
    @test all(row -> ismissing(row.log_score) && occursin("did not converge", row.message), masked_folds)
    @test !masked_result.complete && masked_result.best === nothing
    one_group = select_lv(Y, sources; options..., folds=repeat([1, 2, 2, 2]; inner=2))
    @test occursin("at least two groups", only(one_group.attempts).folds[2].message)
    @test !one_group.complete && one_group.best === nothing

    no_training_count = copy(Y)
    no_training_count[1, 5:8] .= 0
    retained = select_lv(no_training_count, sources; options..., folds)
    @test length(only(retained.attempts).folds) == 2
    @test occursin("positive total count", only(retained.attempts).folds[1].message)
    @test !retained.complete && retained.best === nothing
    no_training_count[1, :] .= 0
    all_failed = select_lv(no_training_count, sources; options..., folds)
    @test all(row -> ismissing(row.log_score) && occursin("positive total count", row.message),
              only(all_failed.attempts).folds)
    @test all_failed.best === nothing
    @test_throws ArgumentError select_lv(no_training_count, sources; ranks, criterion=:bic, family)
end

@testset "structured NB2 rank fit and log-size gradients" begin
    Y = [0 2 6 0 8 1 0 5; 4 0 7 1 0 2 0 6; 2 1 0 3 11 0 1 2]
    family = GLLVModels.NegativeBinomial(1.5, 0.5)
    p, n = size(Y)
    design = GLLVModels._trait_mean_design(p, n)
    y = vec(Float64.(Y))
    trials = ones(length(y))
    for groups in (collect(1:n), repeat(1:(n÷2); inner=2))
        k = maximum(groups)
        K = [0.6^abs(i-j) for i in 1:k, j in 1:k]
        sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
                   SourceCovariance(Matrix{Float64}(I, k, k); groups, name=:tip, rank=1, unique=true)]
        kernels = [s.projection * s.covariance * s.projection' for s in sources]
        projected, lift = GLLVModels._rank_source_span(sources, kernels, p)
        @test (lift === nothing) == (k == n)
        if lift !== nothing
            @test lift * kron(projected[1], Matrix{Float64}(I, p, p)) * lift' ≈
                kron(kernels[1], Matrix{Float64}(I, p, p))
        end
        start = GLLVModels._laplace_rank_start(Y, design, sources; family)
        fg!(F, G, theta) = GLLVModels._laplace_rank_fg!(
            F, G, theta, y, trials, design, projected, sources, p; family, lift)
        for theta in (start, start + 0.2sin.(eachindex(start)))
            gradient = similar(theta)
            @test isfinite(fg!(true, gradient, theta))
            for j in eachindex(theta)
                step = zeros(length(theta))
                step[j] = 1e-5
                numeric = (fg!(true, nothing, theta + step) - fg!(true, nothing, theta - step)) / 2e-5
                @test isapprox(gradient[j], numeric; atol=1e-6, rtol=1e-6)
            end
        end
        short = GLLVModels._fit_laplace_rank_sources(Y; sources, family, iterations=0)
        @test !short.converged && short.sizes ≈ fill(family.r, p)
        fit = GLLVModels._fit_laplace_rank_sources(Y; sources, family, iterations=80)
        fresh = similar(fit.parameters)
        @test fit.loglik > short.loglik && fit.loglik ≈ -fg!(true, fresh, fit.parameters)
        @test fit.gradient_norm ≈ norm(fresh, Inf)
        @test GLLVModels.nobs(fit) == length(Y)
        @test GLLVModels.dof(fit) == 5p
        @test length(fit.sizes) == p && all(>(0), fit.sizes)
        @test maximum(fit.sizes) > minimum(fit.sizes)
        @test isdiag(fit.trait_covariances[1]) && all(>(0), diag(fit.trait_covariances[1]))
        @test_throws ArgumentError GLLVModels._fit_laplace_rank_sources(Y .+ 0.5; sources, family)
        @test_throws ArgumentError GLLVModels._fit_laplace_rank_sources(fill(2^53 + 1, p, n); sources, family)
        @test_throws ArgumentError GLLVModels._fit_laplace_rank_sources(Y; sources, family, N=ones(p, n))
    end
end

@testset "covariance span accounts for source scaling" begin
    sources = [SourceCovariance(ones(1, 1), reshape([1.0, 0.0], 2, 1); name=:a, mode=:indep),
               SourceCovariance(fill(1e34, 1, 1), reshape([0.0, 1e-17], 2, 1); name=:b, mode=:indep)]
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    reduced, lift = GLLVModels._rank_source_span(sources, projected, 3)
    @test lift === nothing && reduced == projected
end

@testset "NB2 selector scores and dispersion diagnostics" begin
    Y = [0 2 6 0 8 1 0 5; 4 0 7 1 0 2 0 6; 2 1 0 3 11 0 1 2]
    p, n = size(Y)
    groups = repeat(1:(n÷2); inner=2)
    source = SourceCovariance(Matrix{Float64}(I, n÷2, n÷2); groups, name=:tip, mode=:indep)
    family = GLLVModels.NegativeBinomial(1.0, 0.5)
    options = (; family, ranks=(tip=0:1,))
    @test_throws ArgumentError select_lv(Y, [source]; options..., criterion=:blocked_cv)
    @test_throws ArgumentError select_lv(Y, [source]; options..., criterion=:bic, N=ones(p, n))
    @test_throws ArgumentError select_lv(Y, [source]; options..., criterion=:bic, site_groups=groups[2:end])
    @test_throws ArgumentError select_lv(Y, [source]; options..., criterion=:bic_sites, site_groups=ones(n))
    short = select_lv(Y, [source]; options..., criterion=:bic, site_groups=groups, iterations=0)
    @test length(short.attempts) == 2 && all(row -> row.status === :nonconverged, short.attempts)
    @test short.best === nothing
    @test all(row -> row.nobs == p*n && row.bic ≈ -2row.loglik + log(p*n)*row.npar, short.attempts)
    @test all(row -> row.bic_sites ≈ -2row.loglik + log(n÷2)*row.npar, short.attempts)

    good = first(short.attempts).fit
    @test GLLVModels._nb2_rank_diagnostic(good, p) === nothing
    @test GLLVModels._nb2_rank_diagnostic((; sizes=[1.0, Inf, 2.0]), p) !== nothing
    flagged = GLLVModels.LaplaceRankSourcesFit(good.beta, good.trait_covariances, good.parameters,
        good.loglik, good.observations, true, 0.0, 0, NamedTuple[], [1.0, 1e4, 2.0], Float64[])
    result = GLLVModels._select_structured_ranks(_ -> flagged, [source], (tip=[0],);
        criterion=:bic, ntraits=p, cells=length(Y), sites=n÷2,
        check_fit=(fit, _) -> GLLVModels._nb2_rank_diagnostic(fit, p))
    row = only(result.attempts)
    @test row.status === :diagnostic_failure
    @test occursin("Poisson-limit", row.message) && occursin("trait rows 2", row.message)
    @test isfinite(row.bic) && row.fit === flagged
    @test result.best === nothing
end

@testset "NB1 predictive point at a singular crossed covariance" begin
    G = GLLVModels
    Y = [1 3 0 2; 4 1 2 5]
    K = [1.0 0.5; 0.5 1.0]
    sources = [SourceCovariance(K; groups=[1,1,2,2], name=:left, rank=1),
               SourceCovariance(K; groups=[1,2,1,2], name=:right, rank=1)]
    family = G.NB1()
    design = G._trait_mean_design(size(Y)...)
    beta = [0.3, 0.1]
    dispersion = [1.0, 2.0]
    fit = (; beta, nb1_dispersion=dispersion, trait_covariances=[diagm([0.15, 0.0]), diagm([0.25, 0.0])])
    joint = G._structured_dispersed_cv_point(Y, design, sources, fit, family)
    active_fit = (; beta=beta[1:1], nb1_dispersion=dispersion[1:1],
                  trait_covariances=[fill(0.15, 1, 1), fill(0.25, 1, 1)])
    active = G._structured_dispersed_cv_point(Y[1:1,:], ones(4, 1), sources, active_fit, family)
    fixed_ll = sum(G._glm_logpdf(G.NB1(dispersion[2]), exp(beta[2]), 1, y) for y in Y[2,:])
    @test joint !== nothing
    @test active !== nothing
    @test joint.value ≈ active.value + fixed_ll atol=1e-9
    invalid_fit = merge(fit, (; trait_covariances=[diagm([0.15, -0.02]), diagm([0.25, 0.0])]))
    @test G._structured_dispersed_cv_point(Y, design, sources, invalid_fit, family) === nothing
end

@testset "Crossed NB1 training and held scores agree with the rank grid" begin
    assets = joinpath(pkgdir(GLLVModels), "docs", "src", "assets")
    data, _ = readdlm(joinpath(assets, "rank-crossed-nb1.csv"), ','; header=true)
    left, right = Int.(data[:, 2]), Int.(data[:, 3])
    Y = permutedims(Int.(data[:, 4:end]))
    sources = [SourceCovariance(readdlm(joinpath(assets, "rank-crossed-$name.csv"), ',', Float64);
                                groups, name, rank=1, unique=true)
               for (groups, name) in ((left, :left), (right, :right))]
    family = GLLVModels.NB1()
    ranks = ([0], 0:1)
    bic = select_lv(Y, sources; criterion=:bic, ranks, family)
    cv = select_lv(Y, sources; criterion=:blocked_cv, ranks, family, folds=left, site_groups=left)
    @test bic.complete && bic.best.ranks == (left=0, right=0)
    @test [row.npar for row in bic.attempts] == [20, 25]
    @test all(row -> row.nobs == length(Y), bic.attempts)
    @test cv.complete && cv.best.ranks == (left=0, right=1)
    held = [fold for row in cv.attempts for fold in row.folds]
    @test length(held) == 10
    @test all(fold -> fold.n_train == 80 && fold.n_held == 20, held)
    @test all(fold -> isfinite(fold.log_score) && fold.log_score <= 0, held)
    @test GLLVModels._check_nb1_held_score(-2.0) == -2.0
    @test_throws r"finite and nonpositive" GLLVModels._check_nb1_held_score(eps())
    @test_throws r"finite and nonpositive" GLLVModels._check_nb1_held_score(-Inf)
end

@testset "NB1 source loadings are used only for crossed groups" begin
    G = GLLVModels
    source(groups, name) = SourceCovariance(Matrix{Float64}(I, maximum(groups), maximum(groups));
                                            groups, name, rank=1, unique=true)
    crossed(groups...) = G._has_crossed_rank_sources([source(g, Symbol(:s, i)) for (i, g) in enumerate(groups)])
    @test crossed([1,1,2,2], [1,2,1,2])
    @test crossed([1,1,2,2], [1,1,2,2], [1,2,1,2])
    @test !crossed([1,1,2,2])
    @test !crossed([1,1,2,2], [1,1,2,2])
    @test !crossed([1,1,2,2], [2,2,1,1])
    @test !crossed([1,1,2,2], [1,2,3,4])

    # Shared groups keep the strict factor for held scores.
    Y = [1 3 0 2; 4 1 2 5]
    fit = (; beta=[0.3, 0.1], nb1_dispersion=[1.0, 2.0],
           trait_covariances=[diagm([0.15, 0.0]), diagm([0.25, 0.0])])
    shared = [source([1,1,2,2], :phy), source([1,1,2,2], :tip)]
    @test G._structured_dispersed_cv_point(Y, G._trait_mean_design(2, 4), shared, fit, G.NB1()) === nothing
end

@testset "optimized NB1 fits with shared groups keep the summed-covariance route" begin
    G = GLLVModels
    data, _ = readdlm(joinpath(pkgdir(G), "docs", "src", "assets", "rank-crossed-nb1.csv"), ','; header=true)
    groups = Int.(data[:, 2])
    Y = permutedims(Int.(data[:, 4:end]))
    p, n = size(Y)
    family = G.NB1()
    sources = [SourceCovariance([0.6^abs(i-j) for i in 1:5, j in 1:5]; groups, name=:phy, rank=1, unique=true),
               SourceCovariance(Matrix{Float64}(I, 5, 5); groups, name=:tip, rank=1, unique=true)]
    # Values recorded at commit 865411723, before crossed NB1 fits used source loadings.
    bic = select_lv(Y, sources; criterion=:bic, ranks=(phy=[0], tip=0:1), family)
    @test bic.best.ranks == (phy=0, tip=0)
    @test bic.best.loglik ≈ -343.99317196 atol=1e-5
    cv = select_lv(Y, sources; criterion=:blocked_cv, ranks=(phy=[0], tip=[0]), family,
                   folds=groups, site_groups=groups)
    @test cv.complete
    @test [fold.log_score for fold in only(cv.attempts).folds] ≈
        [-67.96239982, -70.21664427, -74.74520474, -73.95490604, -71.80008125] atol=1e-4

    # The reported value and gradient are exactly those of the summed-covariance
    # objective. Rounding in the gradient differs when source loadings are used.
    fit = bic.best.fit
    candidate = [SourceCovariance(s.covariance, s.projection; s.name, mode=:indep) for s in sources]
    projected, lift = G._rank_source_span(candidate, [s.projection * s.covariance * s.projection' for s in candidate], p)
    gradient = similar(fit.parameters)
    value = G._laplace_rank_fg!(true, gradient, fit.parameters, vec(Float64.(Y)), ones(length(Y)),
        G._trait_mean_design(p, n), projected, candidate, p; family, lift)
    @test fit.loglik == -value
    @test fit.gradient_norm == norm(gradient, Inf)
end
