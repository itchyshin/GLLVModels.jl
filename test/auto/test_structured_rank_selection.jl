using GLLVModels
using LinearAlgebra
using Test

struct StructuredPoissonFoldFixture
    beta::Vector{Float64}
    trait_covariances::Vector{Matrix{Float64}}
    loglik::Float64
    converged::Bool
    gradient_norm::Float64
end
GLLVModels.loglikelihood(fit::StructuredPoissonFoldFixture) = fit.loglik

@testset "Poisson blocked score uses a joint held block and training inputs" begin
    G = GLLVModels
    kernel = [0.8^abs(i-j) for i in 1:3, j in 1:3]
    source = SourceCovariance(kernel; groups=1:3, name=:phy, mode=:indep)
    Y = reshape([3.0, 0.0, 5.0], 1, 3)
    design = ones(3, 1)
    training = [1]
    beta = [log(3.0)]
    variance = fill(0.42, 1, 1)
    training_loglik = -1.90360500986582
    calls = NamedTuple[]
    function train(data, sources, train_design)
        push!(calls, (; data, projection=only(sources).projection, train_design))
        return StructuredPoissonFoldFixture(beta, [variance], training_loglik, true, 0.0)
    end
    joint = G._structured_poisson_cv_score(Y, design, training, [source], train)
    @test joint ≈ -5.37055329775468 atol=1e-9
    changed = G._structured_poisson_cv_score(reshape([3.0, 7.0, 5.0], 1, 3),
                                             design, training, [source], train)
    @test calls[1] == calls[2]
    @test calls[1].data == reshape([3.0], 1, 1)
    @test changed != joint
    incompatible(args...) = StructuredPoissonFoldFixture(beta, [variance], 0.0, true, 0.0)
    @test_throws ErrorException G._structured_poisson_cv_score(Y, design, training, [source], incompatible)

    result = select_lv(reshape([3, 0, 2, 5], 1, 4),
        [SourceCovariance([0.8^abs(i-j) for i in 1:4, j in 1:4]; groups=1:4, name=:phy, mode=:indep)];
        ranks=(phy=[0],), criterion=:blocked_cv, family=G.Poisson(), folds=[1, 1, 2, 2], iterations=0)
    @test !result.complete && result.best === nothing
    @test all(score -> ismissing(score.log_score), only(result.attempts).folds)
    @test_throws ArgumentError select_lv(Y, [source]; ranks=(phy=[0],), criterion=:blocked_cv,
                                         family=G.Poisson(), folds=[1, 1, 2], site_groups=[1, 1, 2])

    rounded = [1.0 1.0; 1.0 1.0-eps(Float64)]
    loading = G._rank_covariance_loading(rounded, true)
    @test loading * loading' ≈ rounded atol=1e-14
    @test G._rank_covariance_loading(rounded, false) === nothing
    @test G._rank_covariance_loading([1.0 2.0; 2.0 1.0], true) === nothing
end

struct RankSelectionTestFit
    likelihood::Float64
    parameters::Int
    observations::Int
    converged::Bool
end
GLLVModels.loglikelihood(fit::RankSelectionTestFit) = fit.likelihood
GLLVModels.dof(fit::RankSelectionTestFit) = fit.parameters
GLLVModels.nobs(fit::RankSelectionTestFit) = fit.observations

@testset "structured rank grid" begin
    K = Matrix{Float64}(I, 4, 4)
    phy = SourceCovariance(K; groups=1:4, name=:phy, rank=1, unique=true)
    tip = SourceCovariance(K; groups=1:4, name=:tip, rank=1, unique=true)
    fixed = SourceCovariance(K; groups=1:4, name=:fixed, mode=:indep)
    sources = [phy, tip, fixed]
    pick(fitter, ranks) = GLLVModels._select_structured_ranks(fitter, sources, ranks;
        ntraits=5, cells=12, sites=4, criterion=:bic)
    function mixed_outcomes(terms)
        @test terms[3] === fixed
        @test terms[1].rank != 0 || terms[1].mode === :indep
        terms[1].rank == 1 && terms[2].rank == 2 && error("injected failure")
        return RankSelectionTestFit(-20, 4, 12, true)
    end

    result = pick(mixed_outcomes, (tip=[2, 1], phy=[1, 0]))
    @test [row.ranks for row in result.attempts] ==
        [(phy=0, tip=1), (phy=0, tip=2), (phy=1, tip=1), (phy=1, tip=2)]
    @test !result.complete && result.provisional
    @test result.best.ranks == (phy=0, tip=1)
    @test result.best.bic ≈ 40 + log(12) * 4
    @test result.best.bic_sites ≈ 40 + log(4) * 4
    @test length(result.ties) == 3
    @test result.attempts[end].status === :error
    @test occursin("injected failure", result.attempts[end].message)

    all_failed = pick(_ -> RankSelectionTestFit(-20, 4, 12, false), (phy=[0, 1],))
    @test all_failed.best === nothing
    @test !all_failed.complete && !all_failed.provisional
    @test all(row -> row.status === :nonconverged, all_failed.attempts)
    @test all(row -> row.message == "optimizer did not converge", all_failed.attempts)
    wrong_cells = pick(_ -> RankSelectionTestFit(-20, 4, 11, true), (phy=[1],))
    @test wrong_cells.best === nothing
    @test only(wrong_cells.attempts).status === :incomparable
    @test_throws ArgumentError pick(mixed_outcomes, (unknown=[0, 1],))
    @test_throws ArgumentError pick(mixed_outcomes, (phy=[1, 1],))
    @test_throws ArgumentError pick(mixed_outcomes, (phy=[true],))
    @test_throws ArgumentError pick(mixed_outcomes, (phy=[6],))
    @test_throws ArgumentError pick(mixed_outcomes, (phy=[3],))
    @test_throws InterruptException pick(_ -> throw(InterruptException()), (phy=[0],))
end

@testset "structured selection dispatch" begin
    K = Matrix{Float64}(I, 4, 4)
    sources = [SourceCovariance(K; groups=1:4, name=:phy, rank=1, unique=true)]
    @test hasmethod(select_lv, Tuple{Matrix{Float64}})
    @test hasmethod(select_lv, Tuple{Matrix{Float64},Vector{SourceCovariance}})
    @test_throws ArgumentError select_lv(fill(NaN, 3, 4), sources; ranks=(phy=0:1,), criterion=:bic)
    @test_throws ArgumentError select_lv(zeros(3, 4), sources; ranks=(phy=0:1,), criterion=:aicc)
end

@testset "structured blocked rank selection" begin
    K = Matrix{Float64}(I, 4, 4)
    sources = [SourceCovariance(K; groups=1:4, name=:phy, rank=1, unique=true)]
    check(score, refit) = GLLVModels._structured_blocked_grid(
        score, refit, sources, (phy=0:1,), ["a", "a", "b", "b"], 3, 4, 1e-8)
    function fail_one(source, training)
        @test length(training) == 2
        source[1].rank == 1 && first(training) == 1 && error("injected fold failure")
        return -10.0
    end
    refit(source) = (; converged=true, rank=source[1].rank)
    failed = check(fail_one, _ -> error("incomplete grid should not refit"))
    @test !failed.complete
    @test failed.best === nothing
    @test failed.attempts[2].status === :incomplete
    @test occursin("injected fold failure", failed.attempts[2].folds[2].message)
    done = check((source, _) -> -10.0 - source[1].rank, refit)
    @test done.complete
    @test done.best.fit.rank == 0
    @test done.best.blocked_cv == 20.0
    refit_failure = check((source, _) -> -10.0 - source[1].rank, _ -> error("injected refit failure"))
    overflow = check((_, _) -> -floatmax(Float64), refit)
    @test !overflow.complete && overflow.best === nothing
    @test refit_failure.best.fit === nothing
    @test occursin("injected refit failure", refit_failure.refit_message)
    @test_throws ArgumentError select_lv(zeros(3, 4), sources; ranks=(phy=0:1,),
                                        criterion=:blocked_cv, folds=[1, 1, 1, 2])
    @test_throws ArgumentError select_lv(zeros(3, 4), sources; ranks=(phy=0:1,),
                                        criterion=:blocked_cv, folds=[1, 1, NaN, NaN])
end

struct StructuredScoreFixture
    beta::Vector{Float64}
    sigma_eps::Float64
    trait_covariances::Vector{Matrix{Float64}}
    loglik::Float64
    converged::Bool
end
GLLVModels.loglikelihood(fit::StructuredScoreFixture) = fit.loglik

@testset "structured conditional score at fixed training estimates" begin
    p, n = 2, 4
    training = [1, 3]
    train_cells, held_cells = [1, 2, 5, 6], [3, 4, 7, 8]
    Y = reshape(collect(1.0:8.0) ./ 5, p, n)
    X = hcat(ones(p*n), collect(1.0:p*n) ./ n)
    beta = [0.2, 0.1]
    K = [0.7^abs(i-j) for i in 1:n, j in 1:n]
    source = SourceCovariance(K; groups=[2, 1, 4, 3], name=:phy, rank=1, unique=true)
    sigma = 0.3
    trait_covariance = [0.8 0.2; 0.2 0.5]
    projected = source.projection * K * source.projection'
    covariance = kron(projected, trait_covariance) + sigma^2 * I
    density(V, y) = -(length(y) * log(2pi) + logdet(V) + dot(y, V \ y)) / 2
    function fit_training(train_y, sources, design)
        @test train_y == Y[:, training]
        @test design == X[train_cells, :]
        @test only(sources).projection == source.projection[training, :]
        train_ll = density(covariance[train_cells, train_cells],
                           vec(train_y) - design * beta)
        return StructuredScoreFixture(beta, sigma, [trait_covariance], train_ll, true)
    end
    function conditional_score(data)
        centered = vec(data) - X * beta
        train_cov = covariance[train_cells, train_cells]
        cross_cov = covariance[held_cells, train_cells]
        cond_mean = cross_cov * (train_cov \ centered[train_cells])
        cond_cov = covariance[held_cells, held_cells] - cross_cov * (train_cov \ cross_cov')
        return density(cond_cov, centered[held_cells] - cond_mean)
    end
    score(data) = GLLVModels._structured_cv_score(data, X, training, [source], fit_training)
    @test isapprox(score(Y), conditional_score(Y); atol=1e-10, rtol=0)
    changed = copy(Y)
    changed[:, [2, 4]] .+= 5
    @test isapprox(score(changed), conditional_score(changed); atol=1e-10, rtol=0)
    @test abs(score(Y) - score(changed)) > 1
end
