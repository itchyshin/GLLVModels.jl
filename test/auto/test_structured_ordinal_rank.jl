using DelimitedFiles, GLLVModels, LinearAlgebra, Logging, Test

@testset "Complete structured ordinal information criteria" begin
    G = GLLVModels
    Y = [1 2 3 1 2 3 1 2 3 1 2 3;
         1 2 3 4 2 4 3 1 1 3 4 2]
    p, n = size(Y)
    groups = repeat(1:6; inner=2)
    sources = [SourceCovariance([0.6^abs(i-j) for i in 1:6, j in 1:6]; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name=:tip, mode=:indep)]
    options = (; ranks=(phy=[0], tip=[0]), criterion=:bic, site_groups=groups, iterations=0)
    for family_link in ((family=Ordinal(), link=ProbitLink()), (family=OrdinalLogit(), link=LogitLink()))
        selected = select_lv(Float64.(Y), sources; options..., family_link...)
        candidate = only(selected.attempts)
        @test candidate.nobs == length(Y)
        @test candidate.npar == 9
        @test candidate.status == :nonconverged && selected.best === nothing
        @test isfinite(candidate.loglik)
        @test first.(candidate.fit.cutpoints) == [0.0, 0.0]
        @test length.(candidate.fit.cutpoints) == [2, 3]
        @test all(cuts -> all(>(0), diff(cuts)), candidate.fit.cutpoints)
        @test length(candidate.fit.trait_covariances) == 2
        @test all(C -> C ≈ Diagonal(diag(C)), candidate.fit.trait_covariances)
        @test candidate.fit.link isa typeof(family_link.link)

        levels = [3, 4]
        kernels = [s.projection * s.covariance * s.projection' for s in sources]
        reduced, lift = G._rank_source_span(sources, kernels, p)
        factors = G._rank_kernel_factors(sources, lift, p)
        θ = copy(candidate.fit.parameters)
        θ[1:p] .+= [0.2, -0.15]
        g = similar(θ)
        fg(t, gradient=nothing) = G._ordinal_rank_fg!(true, gradient, t, Y, levels,
            reduced, sources, p; family_link.link, lift, kernel_factors=factors)
        @test isfinite(fg(θ, g))
        for j in eachindex(θ)
            plus, minus = copy(θ), copy(θ)
            plus[j] += 2e-5
            minus[j] -= 2e-5
            @test g[j] ≈ (fg(plus) - fg(minus)) / 4e-5 atol=4e-6
        end

        # Zero codes are private placeholders for missing cells. The same
        # masked objective supplies gradients for intercepts, SDs and cutpoints.
        measured = copy(Y)
        measured[1, 1] = measured[2, 2] = 0
        masked_fg(t, gradient=nothing) = G._ordinal_rank_fg!(true, gradient, t, measured, levels,
            reduced, sources, p; family_link.link, lift, kernel_factors=factors)
        @test masked_fg(θ, g) < fg(θ)
        for j in eachindex(θ)
            plus, minus = copy(θ), copy(θ)
            plus[j] += 2e-5
            minus[j] -= 2e-5
            @test g[j] ≈ (masked_fg(plus) - masked_fg(minus)) / 4e-5 atol=4e-6
        end
    end
    logit = select_lv(Y, sources; options..., family=Ordinal())
    @test only(logit.attempts).fit.link isa LogitLink
    @test_throws ArgumentError select_lv(Y, sources; options..., family=OrdinalLogit(), link=ProbitLink())
    @test_throws ArgumentError select_lv(Y, sources; options..., family=G.Normal(), link=ProbitLink())
    @test_throws r"ordinal.*blocked CV" select_lv(Y, sources; ranks=options.ranks, criterion=:blocked_cv, family=Ordinal())
    missing_y = Matrix{Union{Missing,Int}}(Y)
    missing_y[1, 1] = missing
    masked = select_lv(missing_y, sources; options..., family=Ordinal())
    @test only(masked.attempts).nobs == length(Y) - 1
    gap = copy(Y)
    gap[1, gap[1, :] .== 2] .= 1
    @test_throws r"contiguous" select_lv(gap, sources; options..., family=Ordinal())
    @test_throws ArgumentError select_lv(Y .+ 0.25, sources; options..., family=Ordinal())
    @test_throws ArgumentError select_lv(Y, sources; options..., family=Ordinal(), X=ones(length(Y), 1))
    bin = copy(Y)
    bin[1, bin[1, :] .== 3] .= 2
    selected = select_lv(bin, sources; options..., family=Ordinal())
    @test only(selected.attempts).npar == 8
    @test only(selected.attempts).fit.cutpoints[1] == [0.0]
    for link in (LogitLink(), ProbitLink())
        point = G._ordinal_rank_cell(-0.65, Inf, link)
        @test point.logmass ≈ G._ordinal_rank_logcdf(0.65, link) atol=1e-14
    end
    unreplicated = [SourceCovariance(Matrix{Float64}(I, n, n); groups=collect(1:n), name=:tip, mode=:indep)]
    declined = select_lv(Y, unreplicated; ranks=(tip=[0],), criterion=:bic, family=Ordinal(), iterations=0)
    @test only(declined.attempts).status == :error
    @test occursin("observation-level variance", only(declined.attempts).message)
end

@testset "Structured ordinal stable log tails" begin
    G = GLLVModels
    Y = permutedims(hcat(repeat(1:3; inner=4), repeat(1:4; inner=3)))
    cuts = [[0.0, 0.9], [0.0, 0.6, 1.7]]
    points = ((ProbitLink(), [0.35, -0.55], -39.41234241870693),
              (ProbitLink(), [12.0, -12.0], -1328.3082679609724),
              (LogitLink(), [0.35, -0.55], -34.034943634914534),
              (LogitLink(), [32.0, -32.0], -552.9892687984593))
    for (link, beta, reference) in points
        point = G._ordinal_rank_mode_value(Y, zeros(length(Y), 1), beta, cuts, link)
        @test point.value ≈ reference atol=2e-9 rtol=0
        @test point.mode_gradient == 0.0
        for η in beta, (l, u) in ((-Inf, 0.0), (0.0, 0.8), (0.8, Inf))
            terms = G._ordinal_rank_cell(l-η, u-η, link)
            h = 2e-5
            plus = G._ordinal_rank_cell(l-η-h, u-η-h, link)
            minus = G._ordinal_rank_cell(l-η+h, u-η+h, link)
            @test terms.score ≈ (plus.logmass - minus.logmass)/(2h) atol=5e-8
            @test terms.weight ≈ -(plus.score - minus.score)/(2h) atol=5e-8
        end
    end
end

@testset "Structured ordinal native underflow rule" begin
    G = GLLVModels
    for (link, extreme) in ((ProbitLink(), 45.0), (LogitLink(), 800.0))
        for (lower, upper) in ((-Inf, -extreme), (-extreme-1, -extreme),
                               (extreme, extreme+1), (extreme, Inf))
            term = G._ordinal_rank_cell(lower, upper, link)
            @test term.logmass == log(1e-300)
            @test all(iszero, Base.tail(values(term)))
        end
        @test G._ordinal_rank_cell(1.0, 1.0, link).logmass == -Inf
        @test G._ordinal_rank_cell(2.0, 1.0, link).logmass == -Inf
    end
end

@testset "Structured ordinal native log-difference ceiling" begin
    G = GLLVModels
    constant = log(-expm1(-1.2e-16))
    logit = G._ordinal_rank_cell(0.0, 1e-17, LogitLink())
    @test logit.logmass ≈ constant - 2log(2) atol=1e-13
    @test logit.density_lower ≈ -0.5 atol=1e-15
    @test logit.density_upper ≈ 0.5 atol=1e-15
    probit = G._ordinal_rank_cell(0.0, 1e-17, ProbitLink())
    @test probit.logmass ≈ constant - log(2) atol=1e-13
    @test probit.density_lower ≈ -sqrt(2 / π) atol=1e-15
    @test iszero(probit.density_upper)
    @test iszero(probit.score_upper)
    @test iszero(probit.weight_upper)
end

@testset "Ordinal blocked rank selection retains unavailable folds" begin
    groups = repeat(1:4; inner=2)
    folds = repeat(1:2; inner=4)
    kernel = [0.6^abs(i-j) for i in 1:4, j in 1:4]
    sources = [SourceCovariance(kernel; groups, name=:phy, mode=:indep)]
    options = (; ranks=(phy=[0],), criterion=:blocked_cv, family=Ordinal(),
                site_groups=groups, folds, iterations=0)
    Y = [1 1 2 3 1 2 1 2; 1 2 2 1 1 2 1 2]
    result = select_lv(Y, sources; options...)
    candidate = only(result.attempts)
    @test candidate.status === :incomplete && ismissing(candidate.blocked_cv)
    @test result.best === nothing && !result.complete
    @test ismissing(candidate.folds[1].log_score)
    @test occursin("held category", candidate.folds[1].message)
    @test occursin("training", candidate.folds[1].message)
    @test occursin("did not converge", candidate.folds[2].message)
    @test fit_gllvm(Y, sources; options...) === nothing

    gap = copy(Y)
    gap[1, 5:8] .= [1, 3, 1, 3]
    candidate = only(select_lv(gap, sources; options...).attempts)
    @test ismissing(candidate.folds[1].log_score)
    @test occursin("contiguous", candidate.folds[1].message)
    @test occursin("training", candidate.folds[1].message)

    @test_throws r"belongs to more than one fold" select_lv(Y, sources; options..., folds=repeat(1:2, 4))
    single_group_training = repeat([1, 2, 2, 2]; inner=2)
    candidate = only(select_lv(Y, sources; options..., folds=single_group_training).attempts)
    @test occursin("at least two groups", candidate.folds[2].message)
    missing_y = Matrix{Union{Missing,Int}}(Y)
    missing_y[1, 1] = missing
    masked = select_lv(missing_y, sources; options...)
    fold = first(only(masked.attempts).folds)
    @test ismissing(fold.log_score)
    @test occursin("held category", fold.message)
    @test (fold.n_train, fold.n_held, fold.groups_train, fold.groups_held) == (8, 7, 2, 2)
    @test masked.best === nothing && !masked.complete

    mask = trues(size(Y))
    mask[:, 1:4] .= false
    masked = select_lv(Y, sources; options..., mask)
    folds_without_data = only(masked.attempts).folds
    @test occursin("no observed held responses", folds_without_data[1].message)
    @test (folds_without_data[1].n_held, folds_without_data[1].groups_held) == (0, 0)
    @test occursin("at least two groups", folds_without_data[2].message)
    @test (folds_without_data[2].n_train, folds_without_data[2].groups_train) == (0, 0)
    @test masked.best === nothing && !masked.complete
end

@testset "Ordinal held-block score matches independent fixed-point controls" begin
    G = GLLVModels
    # Native R and independent grouped Laplace controls, coevolution f0bf719d.
    Y = [1 2 2 3 3 3 1]
    groups = [1, 1, 1, 1, 2, 2, 2]
    training = 1:4
    changed = [1 2 2 3 1 3 1]
    controls = ((LogitLink(), -5.28040092492467, -2.99950607126398, -3.03484865004055, -2.94796743342369),
                (ProbitLink(), -4.99783547159509, -3.7022801108626, -3.78178950581557, -3.65728754505631))
    for (link, train_ll, correlated_ref, independent_ref, changed_ref) in controls
        fit = G.OrdinalRankSourcesFit([0.35], [ones(1, 1)], [[0.0, 0.9]], link, [0.35, 0.0, log(0.9)],
                                      train_ll, 4, true, 0.0, NamedTuple[])
        function frozen(input, levels, train_sources)
            @test input == Y[:, training]
            @test levels == [3]
            @test only(train_sources).projection == [ones(4) zeros(4)]
            return fit
        end
        function sources(rho)
            cross = rho * sqrt(0.78 * 1.05)
            [SourceCovariance([0.78 cross; cross 1.05]; groups, name=:phy, mode=:indep)]
        end
        score(y, rho) = G._structured_ordinal_cv_score(y, training, sources(rho), frozen)
        @test score(Y, 0.55) ≈ correlated_ref atol=2e-10
        @test score(Y, 0.0) ≈ independent_ref atol=2e-10
        @test score(changed, 0.55) ≈ changed_ref atol=2e-10
        held_point = G._ordinal_rank_cv_point(Y[:, 5:7], G._structured_training_sources(sources(0.0), 5:7), fit)
        @test score(Y, 0.0) ≈ held_point.value atol=2e-10
    end
end

@testset "Structured ordinal fits with unmeasured categories" begin
    G = GLLVModels
    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    table, _ = readdlm(joinpath(assets, "structured-rank-ordinal-responses.csv"), ',', Int; header=true)
    kernel, _ = readdlm(joinpath(assets, "structured-rank-ordinal-kernel.csv"), ',', Float64; header=true)
    Y = permutedims(table[:, 2:end])
    groups = table[:, 1]
    folds = cld.(groups, 6)
    sources = [SourceCovariance(kernel; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, size(kernel)...); groups, name=:tip, mode=:indep)]
    mask = trues(size(Y))
    for fold in unique(folds)
        i = findfirst(==(fold), folds)
        mask[1, i] = mask[3, i+1] = false
    end
    missing_y = Matrix{Union{Missing,Int}}(Y)
    missing_y[.!mask] .= missing
    placeholders = copy(Y)
    placeholders[.!mask] .= -100
    training = findall(!=(1), folds)
    changed = copy(Y)
    changed[1, 2] = Y[1, 2] == 1 ? 2 : 1
    ranks = (phy=[0], tip=[0])
    for link in (LogitLink(), ProbitLink())
        options = (; family=Ordinal(), link, ranks, site_groups=groups)
        initial_mask = select_lv(placeholders, sources; options..., criterion=:bic_sites, mask, iterations=0)
        initial_missing = select_lv(missing_y, sources; options..., criterion=:bic_sites, iterations=0)
        initial, missing_initial = only(initial_mask.attempts), only(initial_missing.attempts)
        @test initial_mask.observation_mask == initial_missing.observation_mask == mask
        @test initial.nobs == 568
        @test initial.fit.parameters == missing_initial.fit.parameters
        @test initial.loglik == missing_initial.loglik
        @test initial.bic ≈ -2initial.loglik + log(568) * initial.npar
        @test initial.bic_sites ≈ -2initial.loglik + log(24) * initial.npar

        fit_candidate(data, levels, candidate) =
            G._fit_ordinal_rank_sources(data, levels, candidate, link; g_tol=1e-6, iterations=500, optimizer=nothing)
        baseline = G._structured_ordinal_cv_point(Y, training, sources, fit_candidate; mask)
        perturbed = G._structured_ordinal_cv_point(changed, training, sources, fit_candidate; mask)
        @test baseline.fit.parameters == perturbed.fit.parameters
        @test baseline.fit.cutpoints == perturbed.fit.cutpoints
        @test baseline.training_loglik == perturbed.training_loglik
        @test baseline.held_score != perturbed.held_score
        @test G.nobs(baseline.fit) == 426
        @test length.(baseline.fit.cutpoints) == [2, 3, 2]

        selected = select_lv(missing_y, sources; options..., criterion=:blocked_cv, folds)
        @test selected.observation_mask == mask
        @test selected.complete && selected.best !== nothing
        @test selected.refit_message === nothing
        scores = only(selected.attempts).folds
        @test all(f -> (f.n_train, f.n_held, f.groups_train, f.groups_held) == (426, 142, 18, 6), scores)
        @test first(scores).log_score ≈ baseline.held_score atol=1e-8 rtol=0
        @test all(C -> C ≈ Diagonal(diag(C)), selected.best.fit.trait_covariances)
        @test G.nobs(selected.best.fit) == 568
        shortcut = with_logger(NullLogger()) do
            fit_gllvm(placeholders, sources; options..., criterion=:blocked_cv, folds, mask)
        end
        @test shortcut !== nothing
        @test shortcut.parameters == selected.best.fit.parameters
        @test G.loglikelihood(shortcut) == G.loglikelihood(selected.best.fit)
    end
end
