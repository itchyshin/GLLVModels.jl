using GLLVModels, LinearAlgebra, Random, Test
@testset "Automatic rank selection on multiple sources" begin
    rng = MersenneTwister(1205)
    n, p = 40, 3
    for nsource in 3:5
        groups = [randperm(rng, n) .% 10 .+ 1 for _ in 1:nsource]
        kernels = [Matrix{Float64}(I, 10, 10) for _ in groups]
        sources = [SourceCovariance(K; groups=g, mode=:indep) for (K, g) in zip(kernels, groups)]
        Y = 0.3 .* randn(rng, p, n)
        for g in groups
            Y .+= randn(rng, p, 10)[:, g]
        end
        Y .+= [1.0, 0.6, -0.7] * randn(rng, 1, 10)[:, first(groups)]
        nmarked = nsource == 3 ? 2 : 1
        candidates = (ntuple(_ -> 0:1, nmarked)..., ntuple(_ -> 0, nsource - nmarked)...)
        marked = [auto_rank.(sources[1:nmarked]); sources[nmarked+1:end]]
        automatic = fit_gllvm(Y, marked;
            ranks=candidates, criterion=:aic, return_selection=true, sigma_eps_fixed=0.3)
        explicit = select_lv(Y, sources; ranks=candidates, criterion=:aic, sigma_eps_fixed=0.3)
        @test automatic.fit !== nothing
        @test explicit.best !== nothing
        @test length(automatic.selection.attempts) == length(explicit.attempts) == 2^nmarked
        @test [row.aic for row in automatic.selection.attempts] ≈
              [row.aic for row in explicit.attempts]
        @test_throws ArgumentError select_lv(Y, sources; ranks=candidates, max_candidates=1)
        @test_throws ArgumentError select_lv(Y, sources; ranks=(0:1, false, candidates[3:end]...))
        @test automatic.selection.bic_sample_sizes.cells == length(Y)
        if nsource == 5
            @test_throws r"32 candidates" select_lv(Y, auto_rank.(sources);
                ranks=ntuple(_ -> 0:1, 5), max_candidates=31)
        end
        named = [SourceCovariance(s.covariance, s.projection; name=Symbol("term_", i),
                                  mode=:indep) for (i, s) in enumerate(sources)]
        @test_throws ArgumentError select_lv(Y, [auto_rank(first(named)), named[2:end]...];
                                             ranks=(term_1=0:1, unknown=[0]))
        @test_throws ArgumentError select_lv(Y, [auto_rank(first(named)), named[2:end]...];
                                             ranks=(term_1=0:1, term_2=[false]))
    end
end

@testset "Gaussian fits at ranks three through five" begin
    # The antithetic basis gives an exact diagonal sample covariance with
    # distinct eigenvalues and an identifiable positive fitted spectrum.
    p = 6
    deviations = Diagonal(sqrt.(p .* [5, 4, 3, 2, 1, 0.3]))
    Y = Matrix(hcat(deviations, -deviations))
    n = size(Y, 2)
    source = SourceCovariance(Matrix{Float64}(I, n, n);
                              groups=1:n, mode=:latent, rank=1)
    selection = select_lv(Y, [source]; ranks=(3:5,), criterion=:aic, sigma_eps_fixed=0.5)
    @test selection.complete && selection.best !== nothing
    @test [row.ranks.source for row in selection.attempts] == [3, 4, 5]
    @test all(row -> row.status === :ok && isfinite(row.aic), selection.attempts)
end
