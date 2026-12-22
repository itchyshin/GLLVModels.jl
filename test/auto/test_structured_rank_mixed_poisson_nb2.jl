using GLLVModels, LinearAlgebra, Random, Test

@testset "Poisson and NB2 rank objective" begin
    G = GLLVModels
    families = [G.NegativeBinomial(2.0, 0.5), G.Poisson(), G.NegativeBinomial(4.0, 0.5)]
    family = G._mixed_rank_response(families, 3)
    @test family isa G._MixedRankResponse
    @test family.nb2 == [true, false, true]
    @test G._rank_dispersion_count(family, 3) == 2

    # Independent one-dimensional Laplace calculation with observed curvature.
    # Repeated trait rows represent different measurements with the same size.
    function reference(y, traits, loading, intercept, sizes)
        function terms(u)
            eta = intercept + loading * u
            means = exp.(eta)
            density = map(eachindex(y)) do i
                size = sizes[traits[i]]
                distribution = iszero(size) ? G.Poisson(means[i]) :
                    G.NegativeBinomial(size, size / (size + means[i]))
                G.logpdf(distribution, Int(y[i]))
            end
            weight = [iszero(sizes[t]) ? means[i] : means[i] * sizes[t] * (sizes[t] + y[i]) /
                      (means[i] + sizes[t])^2 for (i, t) in enumerate(traits)]
            score = [iszero(sizes[t]) ? y[i] - means[i] : sizes[t] * (y[i] - means[i]) /
                     (means[i] + sizes[t]) for (i, t) in enumerate(traits)]
            return (; density, weight, score)
        end
        low, high = -10.0, 10.0
        for _ in 1:100
            center = (low + high) / 2
            if dot(loading, terms(center).score) - center > 0
                low = center
            else
                high = center
            end
        end
        mode = (low + high) / 2
        result = terms(mode)
        return sum(result.density) - (mode^2 + log1p(dot(loading.^2, result.weight))) / 2
    end

    y = [5.0, 0.0, 3.0, 4.0, 0.0]
    traits = [1, 2, 3, 2, 3]
    loading = [0.4, 0.26, -0.3, 0.18, 0.41]
    D = G._trait_mean_design(3, 1)[traits, :]
    beta = [0.3, 0.4, -0.2]
    log_sizes = log.([2.0, 4.0])
    for rows in (1:3, 1:5)
        L = loading[rows]
        point = G._dispersed_rank_mode_value(family, y[rows], ones(length(rows)), D[rows, :],
            L * L', beta, log_sizes, nothing; traits=traits[rows])
        @test point !== nothing
        @test point.value ≈ reference(y[rows], traits[rows], L, D[rows, :] * beta, [2.0, 0.0, 4.0]) atol=1e-10
    end

    groups = repeat(1:4; inner=2)
    Y = Float64[5 1 0 2 0 3 1 1;
                2 0 1 5 2 4 1 2;
                3 0 1 1 1 3 0 2]
    sources = [SourceCovariance([0.6^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, mode=:indep)]
    mask = trues(size(Y))
    mask[3, 2] = false
    Y[3, 2] = -1.0
    opts = (; ranks=(phy=[0], tip=[0]), criterion=:bic, family=families, iterations=0)
    selection = select_lv(Y, sources; opts..., mask)
    row = only(selection.attempts)
    @test row.status === :nonconverged && selection.best === nothing
    @test row.nobs == 23 && row.npar == 11
    @test row.fit.sizes ≈ [2.0, 4.0]
    @test row.fit.gaussian_sd === nothing
    @test isempty(row.fit.shapes)
    @test_throws r"count" select_lv(Y, sources; opts...)
    @test_throws r"no Gaussian residual SD" select_lv(Y, sources; opts..., mask, sigma_eps_fixed=1.0)
    @test_throws ArgumentError select_lv(Y, sources; opts..., mask, N=2)
    @test_throws ArgumentError G._mixed_rank_response([G.Normal(), G.Bernoulli(), G.NegativeBinomial(1.0, 0.5)], 3)
    @test_throws ArgumentError G._mixed_rank_response([G.NegativeBinomial(1.0, 0.5), G.NegativeBinomial(1.0, 0.5)], 2)
    for boundary in (1e-6, 10000.0)
        @test occursin("trait rows 3", G._structured_dispersed_cv_diagnostic(family,
            (; gaussian_sd=nothing, sizes=[2.0, boundary]), 3))
    end
    @test G._structured_dispersed_cv_diagnostic(family,
        (; gaussian_sd=nothing, sizes=[nextfloat(1e-6), prevfloat(10000.0)]), 3) === nothing
    @test_throws ArgumentError G._mixed_rank_response([G.Gamma(), G.Poisson(), G.NegativeBinomial(1.0, 0.5)], 3)
    invalid_count = copy(Y)
    invalid_count[2, 2] = 0.4
    @test_throws r"integer counts in trait row 2" select_lv(invalid_count, sources; opts..., mask)
    unsupported = [first(sources), SourceCovariance(Matrix{Float64}(I, 4, 4);
                                                     groups, name=:tip, mode=:dep)]
    @test_throws r"rank search requires an independent or latent source" select_lv(Y, unsupported; opts..., mask)

    p, n = size(Y)
    for observed in (nothing, G._masked_canonical_rank_data(family, Y, mask))
        clean = copy(Y)
        clean[3, 2] = 0.0
        cells = observed === nothing ? eachindex(vec(Y)) : observed.cells
        data = vec(clean)[cells]
        D = G._trait_mean_design(p, n)[cells, :]
        kernels = [s.projection * s.covariance * s.projection' for s in sources]
        projected, lift = G._rank_source_span(sources, kernels, p)
        theta = G._laplace_rank_start(clean, D, sources; family, observed)
        objective(x, gradient=nothing) = G._laplace_rank_fg!(true, gradient, x, data,
            ones(length(data)), D, projected, sources, p; family, lift=lift[cells, :], observed)
        gradient = similar(theta)
        @test isfinite(objective(theta, gradient))
        for i in eachindex(theta)
            step = zeros(length(theta))
            step[i] = 2e-5
            @test gradient[i] ≈ (objective(theta + step) - objective(theta - step)) / 4e-5 atol=5e-6 rtol=5e-6
        end
    end
end

@testset "Poisson and NB2 measured rank selection" begin
    G = GLLVModels
    rng = MersenneTwister(2941)
    ng = 24
    groups = repeat(1:ng; inner=2)
    folds = cld.(groups, 8)
    p, n = 3, length(groups)
    kernel = [0.65^abs(i-j) for i in 1:ng, j in 1:ng]
    phy_effect = 0.45 .* randn(rng, p, ng) * cholesky(Symmetric(kernel)).U
    tip_effect = [0.35, 0.5, -0.5] * randn(rng, 1, ng) + 0.25 .* randn(rng, p, ng)
    means = exp.([1.55, 1.45, 1.3] .+ (phy_effect + tip_effect)[:, groups])
    generating_sizes = [1.25, 2.0]
    Y = Matrix{Union{Missing,Float64}}(undef, p, n)
    for (row, size) in enumerate(generating_sizes)
        Y[row, :] .= rand.(Ref(rng), G.NegativeBinomial.(size, size ./ (size .+ means[row, :])))
    end
    Y[3, :] .= rand.(Ref(rng), G.Poisson.(means[3, :]))
    complete_y = Float64.(Y)
    for (trait, cell) in ((1, 4), (2, 21), (3, 42))
        Y[trait, cell] = missing
    end
    mask = .!ismissing.(Y)
    sources = [SourceCovariance(kernel; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, ng, ng); groups, name=:tip, mode=:indep)]
    family = [G.NegativeBinomial(1.0, 0.5), G.NegativeBinomial(1.0, 0.5), G.Poisson()]
    opts = (; family, ranks=(phy=[0], tip=0:1), site_groups=groups)

    complete = select_lv(complete_y, sources; family, site_groups=groups, folds,
        ranks=(phy=[0], tip=[0]), criterion=:blocked_cv)
    @test complete.complete && complete.refit_message === nothing
    @test G.nobs(complete.best.fit) == 144 && G.dof(complete.best.fit) == 11
    @test all(f -> f.n_train == 96 && f.n_held == 48 && f.log_score < 0, complete.best.folds)

    ic = select_lv(Y, sources; opts..., criterion=:bic)
    @test ic.complete
    @test [row.npar for row in ic.attempts] == [11, 14]
    @test [row.nobs for row in ic.attempts] == [141, 141]
    for row in ic.attempts
        @test row.bic ≈ -2row.loglik + log(141) * row.npar
        @test row.bic_sites ≈ -2row.loglik + log(ng) * row.npar
    end
    @test ic.best.fit.gaussian_sd === nothing
    @test all(isapprox.(ic.best.fit.sizes, generating_sizes; rtol=0.8))
    ic_shortcut = @test_logs (:info, r"chose structured ranks") match_mode=:any begin
        fit_gllvm(coalesce.(Y, -9.0), sources; opts..., criterion=:bic, mask)
    end
    @test ic_shortcut.parameters == ic.best.fit.parameters

    cv = select_lv(Y, sources; opts..., criterion=:blocked_cv, folds)
    @test cv.complete && cv.refit_message === nothing
    @test cv.best.fit.gaussian_sd === nothing
    @test G.nobs(cv.best.fit) == count(mask)
    for row in cv.attempts
        @test all(f -> f.n_train == 94 && f.n_held == 47 && f.log_score < 0, row.folds)
        @test all(f -> f.groups_train == 16 && f.groups_held == 8, row.folds)
        @test row.blocked_cv ≈ -sum(f -> f.log_score, row.folds)
    end
    mixed = G._mixed_rank_response(family, p)
    design = G._trait_mean_design(p, n)
    training = findall(!=(1), folds)
    function fit_training(data, trials, fit_mask, candidate, D)
        return G._fit_laplace_rank_sources(data; sources=candidate, X=D, mask=fit_mask, N=trials,
            family=mixed, g_tol=1e-6, allow_roundoff_psd=true)
    end
    function held_point(data)
        observed = G._masked_canonical_rank_data(mixed, data, mask)
        return G._masked_canonical_cv_point(mixed, data, nothing, mask, observed, design, training,
                                            sources, fit_training)
    end
    before = held_point(Y)
    perturbed = copy(Y)
    perturbed[1, 1] += 9
    after = held_point(perturbed)
    @test before.fit.parameters == after.fit.parameters
    @test before.training_loglik == after.training_loglik
    @test before.held_score != after.held_score

    cv_shortcut = @test_logs (:info, r"chose structured ranks") match_mode=:any begin
        fit_gllvm(Y, sources; opts..., criterion=:blocked_cv, folds)
    end
    @test cv_shortcut.parameters == cv.best.fit.parameters
    split_group = copy(folds)
    split_group[1] = 2
    @test_throws r"belongs to more than one fold" select_lv(Y, sources; opts..., criterion=:blocked_cv, folds=split_group)

    unsupported_training = copy(Y)
    unsupported_training[2, (folds .!= 1) .& mask[2, :]] .= 0.0
    failed = select_lv(unsupported_training, sources; opts..., criterion=:blocked_cv, folds)
    @test !failed.complete && failed.best === nothing && !failed.provisional
    @test all(r -> r.status === :incomplete && length(r.folds) == 3, failed.attempts)
    @test all(r -> ismissing(first(r.folds).log_score), failed.attempts)
    @test all(r -> occursin("positive observed count in each NB2 trait; trait row 2 has none",
                            first(r.folds).message), failed.attempts)
    @test all(r -> first(r.folds).n_train == 94 && first(r.folds).n_held == 47, failed.attempts)
    no_winner = @test_logs (:info, r"no eligible structured rank combination") match_mode=:any begin
        fit_gllvm(Y, sources; opts..., criterion=:bic, iterations=0)
    end
    @test no_winner === nothing
end
