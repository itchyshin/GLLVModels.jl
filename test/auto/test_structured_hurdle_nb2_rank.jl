using GLLVModels
using LinearAlgebra
using Random
using Test

@testset "named structured hurdle NB2 ranks" begin
    G = GLLVModels
    Y = [0 0 1 9 0 2 14 0 1 12 0 6;
         0 0 0 11 10 0 2 8 0 1 7 3]
    p, n = size(Y)
    groups = repeat(1:6; inner=2)
    sources = [
        SourceCovariance([0.65^abs(i-j) for i in 1:6, j in 1:6]; groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name=:tip, mode=:indep),
    ]
    mask = trues(size(Y))
    mask[2, 12] = false
    options = (; family=G.HurdleNB(), ranks=(phy=[0], tip=[0]), site_groups=groups, mask, iterations=0)
    result = select_lv(Y, sources; options..., criterion=:bic)
    row = only(result.attempts)
    @test (row.nobs, row.npar, row.status) == (23, 5p, :nonconverged)
    @test row.fit isa G.HurdleNB2RankSourcesFit
    @test length(row.fit.count_fit.sizes) == p
    @test all(>(0), row.fit.count_fit.sizes)
    @test G.nobs(row.fit.count_fit) == count(mask .& (Y .> 0))
    @test G.dof(row.fit) == G.dof(row.fit.count_fit) + p
    @test result.observation_mask == mask
    @test row.bic ≈ -2row.loglik + log(count(mask)) * row.npar
    @test row.bic_sites ≈ -2row.loglik + log(length(unique(groups))) * row.npar
    @test G.loglikelihood(row.fit) == G.loglikelihood(row.fit.count_fit) + row.fit.occurrence_loglik
    with_missing = Matrix{Union{Missing,Int}}(Y)
    with_missing[.!mask] .= missing
    recovered = select_lv(with_missing, sources; options..., mask=nothing, criterion=:bic)
    @test recovered.observation_mask == mask
    @test only(recovered.attempts).loglik == row.loglik
    @test_throws r"one intercept per trait" select_lv(Y, sources; options..., criterion=:bic, X=ones(n, 1))
    @test_throws r"uses neither trial counts" select_lv(Y, sources; options..., criterion=:bic, N=ones(size(Y)))

    count_family = G._hurdle_rank_count_family(G.HurdleNB())
    @test count_family isa G.TruncatedNegBin2
    curvature = G._truncnb2_observed_weight(G.TruncatedNegBin2(0.12), 4.0, 1, G.LogLink())
    @test curvature ≈ -0.0361707573 atol=1e-9
end

@testset "hurdle NB2 held fold with zeros only" begin
    G = GLLVModels
    rng = MersenneTwister(1934)
    training_groups = 20
    groups = repeat(1:training_groups + 1; inner=8)
    Y = zeros(Int, 1, length(groups))
    for group in 1:training_groups
        μ = 4.0 * exp(0.6sin(0.65group) + 0.35cos(2group))
        r = 1.8
        law = G.NegativeBinomial(r, r / (r + μ))
        for j in 1:4
            count = rand(rng, law)
            while iszero(count)
                count = rand(rng, law)
            end
            Y[1, 8(group - 1) + j] = count
        end
    end
    folds = ifelse.(groups .== training_groups + 1, 1, 2)
    sources = [
        SourceCovariance([0.7^abs(i-j) for i in 1:training_groups + 1, j in 1:training_groups + 1];
                         groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, training_groups + 1, training_groups + 1);
                         groups, name=:tip, mode=:indep),
    ]
    result = select_lv(Y, sources; family=G.HurdleNB(), ranks=(phy=[0], tip=[0]),
                       criterion=:blocked_cv, site_groups=groups, folds)
    zero_fold = only(filter(f -> f.fold == 1, only(result.attempts).folds))
    @test (zero_fold.n_train, zero_fold.n_held, zero_fold.positive_train, zero_fold.positive_held) == (160, 8, 80, 0)
    @test zero_fold.message === nothing
    @test isapprox(zero_fold.log_score, 8log(0.5); atol=1e-12) === true
    @test !result.complete && result.best === nothing
end
