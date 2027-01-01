using GLLVModels, LinearAlgebra, Random, DelimitedFiles, Test

@testset "Quoted phylogenetic rank formula" begin
    rng = MersenneTwister(41)
    groups = repeat(1:12; inner=3)
    K = [0.6^abs(i-j) for i in 1:12, j in 1:12]
    I12 = Matrix{Float64}(I, 12, 12)
    Y = randn(rng, 3, 36)
    options = (; kernel_env=(K=K,), kernel_labels=1:12, sigma_eps_fixed=.4)
    identity_link = GLLVModels.IdentityLink()
    fixed = gllvm(:(y ~ 1 + phylo_latent(group, vcv=K, d=1) +
                     latent(0 + trait | group, d=0)), Y, (; group=groups);
                     options..., link=identity_link)
    phy = SourceCovariance(K; groups, rank=1, name=:phy)
    tip = SourceCovariance(I12; groups, mode=:indep, name=:tip)
    expected = fit_gaussian_sources(Y; sources=[phy, tip], sigma_eps_fixed=.4)
    @test fixed.loglik == expected.loglik
    @test fixed.trait_covariances == expected.trait_covariances
    fixed_formula = :(y ~ 1 + phylo_latent(group, vcv=K, d=1) + latent(group, d=0))
    @test_throws ArgumentError gllvm(fixed_formula, Y, (; group=groups);
                                    options..., sources=[phy])
    @test_throws ArgumentError gllvm(fixed_formula, Y, (; group=groups);
                                    options..., X=ones(length(Y), 1))
    @test_throws ArgumentError gllvm(
        :(y ~ 1 + phylo_latent(group, vcv=K, d=1) + latent(group, d=2)),
        Y, (; group=groups); options...)
    @test_throws ArgumentError gllvm(
        :(y ~ 1 + phylo_latent(group, vcv=K, d=2, unique=true) + latent(group, d="auto")),
        Y, (; group=groups); options...)
    supported = :(y ~ 1 + phylo_latent(group, vcv=K, d=2) + latent(group, d=0))
    supported_fit = gllvm(supported, Y, (; group=groups); options..., iterations=0)
    @test size(supported_fit.trait_covariances[1]) == (3, 3)
    warm_start = (; options..., start=fixed.parameters, iterations=0)
    @test gllvm(fixed_formula, Y, (; group=groups); warm_start...,
                return_selection=false).loglik ==
          gllvm(fixed_formula, Y, (; group=groups); warm_start...).loglik
    unreplicated = 1:3:size(Y, 2)
    unreplicated_data = (; group=groups[unreplicated])
    kernel_options = (; kernel_env=(K=K,), kernel_labels=1:12, iterations=0)
    @test_throws ArgumentError gllvm(fixed_formula, Y[:, unreplicated],
                                    unreplicated_data; kernel_options...)
    @test_throws ArgumentError gllvm(fixed_formula, Y[:, unreplicated],
                                    unreplicated_data; kernel_options..., return_selection=true)
    @test gllvm(fixed_formula, Y[:, unreplicated], unreplicated_data; kernel_options...,
                sigma_eps_fixed=.4).sigma_eps == .4
    auto_formula = :(y ~ 1 + phylo_latent(group, vcv=K, d=1) + latent(group, d="auto"))
    @test_throws ArgumentError gllvm(auto_formula, Y[:, unreplicated], unreplicated_data;
                                    kernel_options...)
    auto_loadings = :(y ~ 1 + phylo_latent(group, vcv=K, d=1) +
                       latent(group, d="auto", unique=false))
    @test_throws ArgumentError gllvm(auto_loadings, Y[:, unreplicated], unreplicated_data;
                                    kernel_options..., ranks=(tip=[1, 3],))
    @test isfinite(gllvm(fixed_formula, Y, (; group=groups); kernel_options...).loglik)
    formula = :(y ~ 1 + phylo_latent(group, vcv=K, d=1) +
                 latent(0 + trait | group, d="auto"))
    auto = gllvm(formula, Y, (; group=groups); options..., link=identity_link,
                 return_selection=true)
    direct = fit_gllvm(Y, [phy, auto_rank(tip)]; sigma_eps_fixed=.4, return_selection=true)
    scores(result) = [(r.ranks, r.status, r.bic) for r in result.selection.attempts]
    @test scores(auto) == scores(direct)
    @test auto.selection.best.ranks == direct.selection.best.ranks
    @test_throws ArgumentError gllvm(
        :(y ~ 1 + phylo_latent(group, vcv=K, d=0) + latent(group)), Y,
        (; group=groups); options...)
    @test_throws ArgumentError gllvm(formula, Y, (; group=groups);
                                     kernel_env=(K=K,), kernel_labels=2:13)

    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    data, _ = readdlm(joinpath(assets, "structured-rank-mixed-gaussian-gamma-nb2-bernoulli.csv"), ','; header=true)
    K = readdlm(joinpath(assets, "structured-rank-mixed-gaussian-nb2-kernel.csv"), ',', Float64)
    groups = Int.(data[:, 1])
    Y = permutedims(map(x -> x == "NA" ? missing : Float64(x), data[:, 3:end]))
    family = [GLLVModels.Normal(), GLLVModels.NegativeBinomial(2, .5),
              GLLVModels.Gamma(3, 1), GLLVModels.Bernoulli()]
    paired = gllvm(:(y ~ 1 + phylo_latent(0 + trait | group, vcv=K, d="auto", unique=true) +
                      latent(0 + trait | group, d="auto")), Y, (; group=groups);
                   kernel_env=(K=K,), kernel_labels=1:size(K, 1), family, return_selection=true)
    sources = [SourceCovariance(K; groups, mode=:indep, name=:phy),
               SourceCovariance(Matrix{Float64}(I, size(K)...); groups, mode=:indep, name=:tip)]
    direct = fit_gllvm(Y, auto_rank.(sources); family, return_selection=true)
    fixed_mixed = gllvm(:(y ~ 1 + phylo_latent(group, vcv=K, d=0, unique=true) +
                            latent(0 + trait | group, d=1)), Y, (; group=groups);
                         kernel_env=(K=K,), kernel_labels=1:size(K, 1), family)
    @test fixed_mixed.loglik ≈ direct.fit.loglik
    @test paired.selection.complete
    @test scores(paired) == scores(direct)
    @test paired.fit.loglik == direct.fit.loglik
    @test paired.fit.trait_covariances == direct.fit.trait_covariances
    @test paired.fit.parameters == direct.fit.parameters

    # gllvmTMB eff34b66e, automatic BIC on the shared tutorial fixture.
    r_ranks = [(phy=0, tip=0), (phy=0, tip=1), (phy=1, tip=0), (phy=1, tip=1)]
    r_loglik = [-1091.034719631943, -1070.111597887514, -1074.703140918653, -1063.946453676629]
    r_bic = [2278.611694789427, 2262.510052774048, 2271.693138836325, 2275.924365825755]
    attempts = paired.selection.attempts
    @test [r.ranks for r in attempts] == r_ranks
    @test all(r -> r.status === :ok, attempts)
    @test [r.npar for r in attempts] == [15, 19, 19, 23]
    @test all(r -> r.nobs == 624, attempts)
    @test paired.selection.best.ranks == r_ranks[argmin(r_bic)]
    @test all(isapprox.([r.loglik for r in attempts], r_loglik; atol=.002, rtol=0))
    @test all(isapprox.([r.bic for r in attempts], r_bic; atol=.004, rtol=0))
    @test fixed_mixed.loglik ≈ r_loglik[2] atol=.002 rtol=0

    @testset "Fixed animal relationship matrix" begin
        animal_formula = :(y ~ 1 + animal_latent(group, A=K, d=1, unique=true) +
                             latent(0 + trait | group, d=1))
        options = (; kernel_env=(K=K,), kernel_labels=1:size(K, 1), family)
        animal = gllvm(animal_formula, Y, (; group=groups); options...)
        animal_source = SourceCovariance(K; groups, name=:animal, rank=1, unique=true)
        expected = fit_gllvm(Y, [animal_source, sources[2]]; family, ranks=(1, 1))
        @test animal.loglik == expected.loglik
        @test animal.trait_covariances == expected.trait_covariances
        # R gllvmTMB eff34b66e, animal_latent(A=A, d=1, unique=TRUE) plus
        # latent(d=1), same shared fixture and mask. See the tutorial example.
        @test animal.loglik ≈ -1063.946453676629 atol=.002 rtol=0
        @test length(animal.parameters) == 23
        r_phy = [
            0.112565138249456 0.233089036332341 -0.169534776741606 0.0512781162100901
            0.233089036332341 0.482658305255615 -0.351056271507005 0.106181779529836
            -0.169534776741606 -0.351056271507005 0.255336962862645 -0.0772301630736095
            0.0512781162100901 0.106181779529836 -0.0772301630736095 0.0233593224021716
        ]
        @test maximum(abs, animal.trait_covariances[1] - r_phy) < .002
        r_unit = [
            0.737434029746599 -0.54824550720245 0.53278862597698 0.473727413259483
            -0.54824550720245 0.428841673827958 -0.396101832432149 -0.352192759598307
            0.53278862597698 -0.396101832432149 0.599925392965241 0.342263263447286
            0.473727413259483 -0.352192759598307 0.342263263447286 0.304322371526993
        ]
        @test maximum(abs, animal.trait_covariances[2] - r_unit) < .002
        for unsupported in [
            :(y ~ 1 + animal_latent(group, pedigree=K) + latent(group)),
            :(y ~ 1 + animal_latent(group, Ainv=K) + latent(group)),
            :(y ~ 1 + animal_latent(group, A=K, d="auto") + latent(group)),
            :(y ~ 1 + animal_latent(group, A=K) + latent(group, d="auto")),
            :(y ~ 1 + animal_latent(group, A=K) + latent(other)),
        ]
            @test_throws ArgumentError gllvm(unsupported, Y, (; group=groups, other=groups);
                                               options...)
        end
        @test_throws DimensionMismatch gllvm(animal_formula, Y, (; group=groups);
            kernel_env=(K=K,), kernel_labels=1:(size(K, 1) + 1), family)
    end
end
