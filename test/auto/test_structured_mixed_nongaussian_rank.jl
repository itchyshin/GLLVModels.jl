using GLLVModels
using LinearAlgebra
using Test

@testset "structured mixed responses with no Gaussian residual" begin
    G = GLLVModels
    p, n = 5, 8
    amounts = [0.2 2.0 0.7 3.2 2.0 1.1 2.4 5.2;
               1.1 1.6 2.2 0.5 1.3 0.1 4.1 0.8;
               0.3 0.7 0.6 3.2 2.5 0.2 3.2 1.8;
               0.8 1.7 2.6 0.2 3.5 2.2 1.2 4.8;
               1.3 0.8 0.6 2.2 1.5 2.0 2.2 1.4]
    binary = [0 1 0 1 1 0 1 0;
              1 0 0 1 1 0 0 1;
              1 0 1 0 0 1 0 1;
              0 1 1 0 1 0 0 1;
              0 1 0 1 1 0 1 0]
    counts = [2 0 1 5 2 4 1 2;
              1 2 0 2 4 1 0 2;
              0 1 1 4 2 3 0 1;
              3 1 2 0 4 1 0 2;
              0 2 0 2 3 1 2 1]
    groups = repeat(1:4; inner=2)
    sources = [
        SourceCovariance([0.7^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, mode=:indep),
    ]
    types = Dict('E' => G.Exponential(), 'P' => G.Poisson(), 'B' => G.Bernoulli())
    data = Dict('E' => amounts, 'P' => counts, 'B' => binary)
    assemble(layout) = [Float64(data[marker][trait, unit])
                        for (trait, marker) in enumerate(layout), unit in 1:n]
    mask = trues(p, n)
    mask[2, 1] = false
    mask[5, n] = false
    options = (; ranks=(phy=[0], tip=[0]), criterion=:bic, iterations=0)
    raw_design = G._trait_mean_design(p, n)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    reduced, lift = G._rank_source_span(sources, projected, p)

    for layout in ("EEPPE", "BBPPB", "EEBBE", "EBPEB")
        @testset "$layout" begin
            Y = assemble(layout)
            families = [types[marker] for marker in layout]
            selected = select_lv(Y, sources; options..., family=families, mask)
            row = only(selected.attempts)
            @test row.status === :nonconverged
            @test (row.nobs, row.npar) == (38, 15)
            @test row.fit.gaussian_sd === nothing
            @test isempty(row.fit.shapes)
            @test only(select_lv(Y, sources; options..., family=families).attempts).nobs == length(Y)
            hidden = copy(Y)
            hidden[.!mask] .= Inf
            @test only(select_lv(hidden, sources; options..., family=families, mask).attempts).loglik ==
                  row.loglik
            @test_throws r"has no Gaussian residual SD" select_lv(Y, sources; options..., family=families,
                                                                 mask, sigma_eps_fixed=0.5)

            family = G._mixed_rank_response(families, p)
            for masked in (false, true)
                observed = masked ? G._masked_canonical_rank_data(family, Y, mask) : nothing
                cells = masked ? observed.cells : eachindex(vec(Y))
                design = raw_design[cells, :]
                theta = G._laplace_rank_start(Y, design, sources; family, observed)
                lifted = lift[cells, :]
                fg(x, gradient=nothing) = G._laplace_rank_fg!(true, gradient, x, vec(Y)[cells],
                    ones(length(cells)), design, reduced, sources, p; family, lift=lifted, observed)
                gradient = similar(theta)
                @test length(theta) == 15 && isfinite(fg(theta, gradient))
                for j in eachindex(theta)
                    step = zeros(length(theta))
                    step[j] = 2e-5
                    @test gradient[j] ≈ (fg(theta + step) - fg(theta - step)) / 4e-5 atol=5e-6 rtol=5e-6
                end
            end

            # A zero latent covariance leaves exactly the product of
            # the normalized observation laws with no extra coordinate.
            y = Y[:, 1]
            beta = collect(range(-0.2, 0.5; length=p))
            covariance = zeros(p, p)
            point = G._dispersed_rank_mode_value(family, y, ones(p), Matrix{Float64}(I, p, p),
                covariance, beta, Float64[], nothing)
            expected = sum(enumerate(layout)) do (i, marker)
                distribution = if marker == 'B'
                    G.Bernoulli(inv(1 + exp(-beta[i])))
                elseif marker == 'P'
                    G.Poisson(exp(beta[i]))
                else
                    G.Exponential(exp(beta[i]))
                end
                G.logpdf(distribution, y[i])
            end
            @test point !== nothing
            @test point.value ≈ expected atol=1e-11
        end
    end

    binary_families = [types[marker] for marker in "EEBBE"]
    concentrated = assemble("EEBBE")
    concentrated[3, :] .= [1, 1, 0, 1, 0, 0, 0, 0]
    folds = repeat(1:2; inner=4)
    cv = select_lv(concentrated, sources; ranks=options.ranks, family=binary_families, mask,
                   criterion=:blocked_cv, site_groups=groups, folds, iterations=0)
    @test !cv.complete && cv.best === nothing
    failure = only(cv.attempts).folds[1]
    @test ismissing(failure.log_score)
    @test occursin(r"Bernoulli.*both outcomes.*trait row 3", failure.message)
    @test (failure.n_train, failure.n_held, failure.groups_train, failure.groups_held) == (19, 19, 2, 2)
    @test_throws r"Bernoulli.*implicitly uses one trial" select_lv(concentrated, sources;
        options..., family=binary_families, mask, N=1)
    @test_throws ArgumentError G._mixed_rank_response([G.Poisson(), G.Poisson()], 2)
    @test_throws ArgumentError G._mixed_rank_response([G.Poisson(), G.Binomial()], 2)
end
