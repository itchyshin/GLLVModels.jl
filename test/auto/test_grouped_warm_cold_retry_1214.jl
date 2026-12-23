# `fit_grouped_nongaussian` warm-starts each inner Laplace solve from the mode of the last
# successful evaluation. That mode can belong to a distant parameter value (a long line
# search step); at the next value it can put the linear predictor outside the kernel's
# domain before the first Newton step. The warm solve then failed where a cold solve
# succeeds, the objective returned its failure sentinel, and because the cache was never
# reset every later evaluation failed too. The default fit stopped unconverged, far
# below the optimum.

using Test
using GLLVModels
using Random
using SparseArrays
using Distributions

const _W1214 = GLLVModels

@testset "grouped non-Gaussian: a failed warm inner solve is repeated cold (1214)" begin
    @testset "kernel: a distant b_init fails where the cold start succeeds" begin
        n = 6
        Z = sparse(1:n, 1:n, 1.0)
        y = [0.0, 0, 0, 0, 0, 5000]
        solve(σ, b0) = _W1214.joint_grouped_laplace_loglik(Poisson(), y, ones(n), ones(n, 1),
            [log(5.0)], σ * Z; link = _W1214.LogLink(), b_init = b0)
        far = solve(0.05, nothing)
        @test far.status === :ok
        @test solve(3.0, nothing).status === :ok
        # The premise of the objective-level test below: this warm start does fail.
        @test solve(3.0, far.mode).status !== :ok
    end

    @testset "objective: warm and cold closures agree after a distant evaluation" begin
        n = 6
        data = reshape([0.0, 0, 0, 0, 0, 5000], 1, n)
        trials = ones(1, n)
        D = ones(n, 1)
        terms = [_W1214.GroupingTerm(:unit; mode = :indep)]
        incidences = [sparse(1:n, 1:n, 1.0)]
        make(warm) = _W1214._grouped_nongaussian_objective(data, trials, D, terms, incidences,
            :poisson; inner_maxiter = 100, inner_tol = 1e-8, warm_start_inner = warm)
        cold = make(false)
        warm = make(true)
        near = [log(5.0), log(0.05)]
        far = [log(5.0), log(3.0)]
        @test warm(near) ≈ cold(near) rtol = 1e-10
        value = warm(far)                      # cache holds the mode found at `near`
        @test value < 1e11                     # not the failure sentinel
        @test value ≈ cold(far) rtol = 1e-8
        @test warm(far) ≈ cold(far) rtol = 1e-8    # and the cache has recovered
        @test warm(near) ≈ cold(near) rtol = 1e-8
    end

    # Seeds on which the default fit of origin/main 28236ce91 stopped unconverged, 37 to 65
    # log-likelihood units below the cold-start fit (Julia 1.12.6 and 1.13.4).
    @testset "fit: the default reaches the cold-start optimum (seed $seed)" for seed in (2, 3, 13)
        rng = Random.MersenneTwister(seed)
        p, ng, per = 3, 40, 3
        unit = repeat(1:ng, inner = per)
        η = 1.0 .+ 2.5 .* randn(rng, p, ng)[:, unit]
        Y = Float64.(rand.(rng, NegativeBinomial.(2.0, 2.0 ./ (2.0 .+ exp.(η)))))
        fit(; kw...) = _W1214.fit_grouped_nongaussian(Y; family = NegativeBinomial(2.0, 0.5),
            terms = [_W1214.GroupingTerm(:unit; mode = :indep)], unit = unit, kw...)
        cold = fit(; warm_start_inner = false)
        default = fit()
        @test cold.converged
        @test default.converged
        @test default.stopping_reason === :converged
        @test default.loglik ≈ cold.loglik atol = 1e-3
    end
end
