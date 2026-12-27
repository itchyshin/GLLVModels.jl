using GLLVModels
using LinearAlgebra
using Test

@testset "Gaussian-containing structured mixed subsets" begin
    G = GLLVModels
    gaussian = [-0.6 -0.3 0.2 0.45 0.6 0.8 -0.25 -0.53;
                -0.8 0.2 0.3 0.8 -0.2 -0.3 0.4 0.9]
    amounts = [0.1 2.0 0.5 3.2 2.0 1.1 2.4 5.2;
               1.1 1.6 2.2 0.5 1.3 0.1 4.1 0.8;
               0.3 0.7 0.6 3.2 2.5 0.2 3.2 1.8]
    binary = [0 1 0 1 1 0 1 0;
              1 0 0 1 1 0 0 1;
              1 0 1 0 0 1 0 1]
    counts = [2 0 1 5 2 4 1 2]
    p, n = 5, 8
    groups = repeat(1:4; inner=2)
    sources = [
        SourceCovariance([0.7^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, mode=:indep),
    ]
    layouts = (
        (vcat(gaussian, amounts), [G.Exponential(), G.Exponential(), G.Exponential()]),
        (vcat(gaussian, binary), [G.Bernoulli(), G.Bernoulli(), G.Bernoulli()]),
        (vcat(gaussian, counts, binary[2:3, :]), [G.Poisson(), G.Bernoulli(), G.Bernoulli()]),
        (vcat(gaussian, amounts[1:2, :], binary[3:3, :]), [G.Exponential(), G.Exponential(), G.Bernoulli()]),
    )
    mask = trues(p, n)
    mask[3, 1] = false
    mask[5, n] = false
    options = (; ranks=(phy=[0], tip=[0]), criterion=:bic, iterations=0)
    raw_design = G._trait_mean_design(p, n)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    reduced, lift = G._rank_source_span(sources, projected, p)
    for (Y, additional) in layouts
        families = [G.Normal(), G.Normal(), additional...]
        selected = select_lv(Y, sources; options..., family=families, mask)
        row = only(selected.attempts)
        @test row.status === :nonconverged
        @test row.nobs == 38 && row.npar == 16
        @test row.fit.gaussian_sd == 0.5
        @test isempty(row.fit.shapes)
        @test only(select_lv(Y, sources; options..., family=families).attempts).nobs == length(Y)

        family = G._mixed_rank_response(families, p)
        observed = G._masked_canonical_rank_data(family, Y, mask)
        design = raw_design[observed.cells, :]
        lifted = lift[observed.cells, :]
        theta = G._laplace_rank_start(Y, design, sources; family, observed)
        fg(x, gradient=nothing) = G._laplace_rank_fg!(true, gradient, x, observed.y, observed.trials,
            design, reduced, sources, p; family, lift=lifted, observed)
        gradient = similar(theta)
        @test isfinite(fg(theta, gradient))
        for j in eachindex(theta)
            step = zeros(length(theta))
            step[j] = 2e-5
            @test gradient[j] ≈ (fg(theta + step) - fg(theta - step)) / 4e-5 atol=5e-6 rtol=5e-6
        end

        hidden = copy(Y)
        hidden[.!mask] .= Inf
        @test only(select_lv(hidden, sources; options..., family=families, mask).attempts).fit.loglik ==
              row.fit.loglik
    end

    binary_families = [G.Normal(), G.Normal(), G.Bernoulli(), G.Bernoulli(), G.Bernoulli()]
    concentrated = vcat(gaussian, binary)
    concentrated[4, :] .= [1, 1, 0, 1, 0, 0, 0, 0]
    folds = repeat(1:2; inner=4)
    cv = select_lv(concentrated, sources; ranks=options.ranks, family=binary_families, mask,
                   criterion=:blocked_cv, site_groups=groups, folds, iterations=0)
    failure = only(cv.attempts).folds[1]
    @test !cv.complete && cv.best === nothing
    @test ismissing(failure.log_score)
    @test occursin(r"Bernoulli.*both outcomes.*trait row 4", failure.message)
    @test (failure.n_train, failure.n_held, failure.groups_train, failure.groups_held) == (19, 19, 2, 2)
    @test_throws r"Bernoulli.*implicitly uses one trial" select_lv(concentrated, sources;
        options..., family=binary_families, mask, N=1)

    amount_families = [G.Normal(), G.Normal(), G.Exponential(), G.Exponential(), G.Exponential()]
    invalid_amount = vcat(gaussian, amounts)
    invalid_amount[4, 2] = 0
    @test_throws r"positive finite Exponential.*trait row 4" select_lv(invalid_amount, sources;
        options..., family=amount_families, mask)
    @test !any(G._mixed_rank_response([G.Poisson(), G.Exponential(), G.Bernoulli()], 3).gaussian)
    @test_throws ArgumentError G._mixed_rank_response([G.Normal(), G.Normal()], 2)
    @test_throws ArgumentError G._mixed_rank_response([G.Normal(), G.Gamma(), G.Bernoulli()], 3)
    @test_throws ArgumentError G._mixed_rank_response([G.Normal(), G.Binomial()], 2)
end
