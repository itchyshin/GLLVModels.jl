using GLLVModels, DelimitedFiles, LinearAlgebra, Test

@testset "Replicated Gaussian animal formula BIC" begin
    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    asset(name) = joinpath(assets, "animal-replicated-$name")
    Y = permutedims(readdlm(asset("Y-observations.csv"), ',', Float64))
    A = readdlm(asset("A-ordered.csv"), ',', Float64)
    labels = readlines(asset("labels.txt"))
    observations = readlines(asset("observation-groups.txt"))
    groups = Int.(indexin(observations, labels))
    data = (; site=observations)
    options = (; kernel_env=(A=A,), kernel_labels=labels)
    auto = :(y ~ 1 + animal_latent(0 + trait | site, A=A, d="auto", unique=true) +
              latent(0 + trait | site, d="auto", unique=true))
    result = gllvm(auto, Y, data; options..., return_selection=true)
    assigned = gllvm(auto, Y, data; options..., site_groups=observations, return_selection=true)
    sources = [
        SourceCovariance(A; groups, name=:animal, rank=1, unique=true),
        SourceCovariance(Matrix{Float64}(I, size(A)...); groups, name=:tip, rank=1, unique=true),
    ]
    explicit = select_lv(Y, sources; ranks=(animal=0:1, tip=0:1),
                         site_groups=groups, criterion=:bic)
    score(r) = (; r.ranks, r.status, r.loglik, r.nobs, r.npar, r.bic)
    @test result.selection.complete && assigned.selection.complete && explicit.complete
    @test score.(result.selection.attempts) == score.(assigned.selection.attempts) ==
          score.(explicit.attempts)
    @test result.selection.best.ranks == explicit.best.ranks == (animal=0, tip=0)
    @test result.fit.trait_covariances == explicit.best.fit.trait_covariances
    @test result.selection.bic_sample_sizes == (cells=128, sites=16)
    r_ll = [-139.446916892260, -134.682445570393, -134.014640910661, -130.108988386264]
    r_bic = [341.970227215476, 351.849405627420, 350.513796307955, 362.110612314841]
    attempts = result.selection.attempts
    @test getproperty.(attempts, :loglik) ≈ r_ll atol=1e-4 rtol=0
    @test getproperty.(attempts, :bic) ≈ r_bic atol=2e-4 rtol=0
    @test getproperty.(attempts, :npar) == [13, 17, 17, 21]
    W = sources[1].projection
    K_A = W * A * W'
    K_I = W * W'
    for row in attempts
        a, t = row.ranks
        numeric = :(y ~ 1 + animal_latent(0 + trait | site, A=A, d=$a, unique=true) +
                     latent(0 + trait | site, d=$t, unique=true))
        fit = gllvm(numeric, Y, data; options...)
        @test fit.converged && row.fit.converged && !fit.residual_fixed
        @test fit.loglik ≈ row.loglik atol=1e-4 rtol=0
        @test fit.sigma_eps ≈ row.fit.sigma_eps atol=1e-5 rtol=0
        @test row.fit.sigma_eps ≈ .289344 atol=1e-5 rtol=0
        @test maximum(abs, fit.trait_covariances[1]-row.fit.trait_covariances[1]) < 2e-3
        @test maximum(abs, fit.trait_covariances[2]-row.fit.trait_covariances[2]) < 2e-3
        V = kron(K_A, row.fit.trait_covariances[1]) + kron(K_I, row.fit.trait_covariances[2]) +
            row.fit.sigma_eps^2 * I
        factor = cholesky(Symmetric(V))
        rebuilt = -.5 * (length(Y)*log(2pi) + logdet(factor) +
                         sum(abs2, factor.L \ vec(Y .- row.fit.beta)))
        @test rebuilt ≈ row.loglik atol=1e-9 rtol=0
    end

    fixed_sd = gllvm(auto, Y, data; options..., sigma_eps_fixed=.30,
                       ranks=([0], [0]), return_selection=true)
    @test fixed_sd.fit.residual_fixed && fixed_sd.fit.sigma_eps == .30
    @test only(fixed_sd.selection.attempts).npar == 12

    @test_throws ArgumentError gllvm(auto, Y, data; options..., site_groups=collect(1:size(Y, 2)))
    @test_throws ArgumentError gllvm(auto, Y, data; options..., site_groups=observations[1:end-1])
    @test_throws ArgumentError gllvm(auto, Y[:, 1:2:end], (; site=labels); options...)
    @test_throws ArgumentError gllvm(auto, Y, data; options..., sigma_eps_fixed=-1)
    @test_throws ArgumentError gllvm(auto, Y, data; options..., criterion=:blocked_cv)
    @test_throws ArgumentError gllvm(auto, Y, data; options...,
                                     kernel_env=(A=Matrix{Float64}(I, size(A)...),))

    first_observation = findfirst(==(labels[1]), observations)
    second_observation = findfirst(==(labels[2]), observations)
    unbalanced = [fill(first_observation, 4); second_observation]
    near_identity = [1 1.1e-10; 1.1e-10 1]
    @test_throws r"distinct animal and ordinary group covariance" gllvm(
        auto, Y[:, unbalanced], (; site=observations[unbalanced]);
        kernel_env=(A=near_identity,), kernel_labels=labels[1:2])
end
