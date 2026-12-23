# cv_gllvm: options the fold fits use but the held-out scoring does not are refused.
#
# On main, `X_lv` and `row_eff = :fixed` were passed to the fold fits and then ignored when the
# held-out cells were scored: the site scores were centred at 0 instead of X_lv * alpha_lv, and
# the row effect was left out of every held-out mean. The call returned a CVResult with no
# message, and the score did not describe the fitted model.
# For the Gaussian family `row_eff`, `pervar` and `disp_group` stopped with a raw MethodError.
# The precedent is `offset`, refused for the same reason (#772).

using Test, GLLVModels, Random
using Distributions: Poisson, Normal, Binomial

@testset "cv_gllvm refuses options its scoring ignores (f8-17)" begin
    rng = MersenneTwister(20261215)
    p, n = 6, 60
    Λ = 0.6 .* randn(rng, p, 1)
    β = 0.5 .+ 0.3 .* randn(rng, p)
    xlv = reshape(randn(rng, n), n, 1)
    z = 1.5 .* xlv .+ randn(rng, n, 1)            # latent mean driven by the site covariate
    α = 1.5 .* randn(rng, n)                       # strong row effect
    Yx = [rand(rng, Poisson(exp(β[t] + Λ[t, 1] * z[s, 1]))) for t in 1:p, s in 1:n]
    Yr = [rand(rng, Poisson(exp(β[t] + α[s] + Λ[t, 1] * randn(rng)))) for t in 1:p, s in 1:n]
    Yn = [β[t] + α[s] + Λ[t, 1] * z[s, 1] + 0.3 * randn(rng) for t in 1:p, s in 1:n]
    Yb = [rand(rng, Binomial(1, 1 / (1 + exp(-(β[t] + Λ[t, 1] * z[s, 1]))))) for t in 1:p, s in 1:n]

    @testset "X_lv, split = $sp" for sp in (:random, :site, :species)
        @test_throws ArgumentError cv_gllvm(Yx; family = Poisson(), K = 1, k_folds = 3, split = sp,
                                            rng = MersenneTwister(1), X_lv = xlv)
    end
    @test_throws ArgumentError cv_gllvm(Yb; family = Binomial(), K = 1, k_folds = 3,
                                        rng = MersenneTwister(1), X_lv = xlv)
    err = try
        cv_gllvm(Yx; family = Poisson(), K = 1, k_folds = 3, rng = MersenneTwister(1), X_lv = xlv)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("X_lv", sprint(showerror, err))
    @test occursin("does not describe the fitted model", sprint(showerror, err))

    @testset "row_eff = $re, split = $sp" for re in (:fixed, :random), sp in (:random, :site)
        @test_throws ArgumentError cv_gllvm(Yr; family = Poisson(), K = 1, k_folds = 3, split = sp,
                                            rng = MersenneTwister(1), row_eff = re)
    end
    err = try
        cv_gllvm(Yr; family = Poisson(), K = 1, k_folds = 3, rng = MersenneTwister(1), row_eff = :fixed)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("row_eff", sprint(showerror, err))
    @test occursin("does not describe the fitted model", sprint(showerror, err))

    @testset "Gaussian: $(first(keys(kw)))" for kw in ((; row_eff = :fixed), (; pervar = true),
                                                         (; disp_group = :species), (; X_lv = xlv))
        @test_throws ArgumentError cv_gllvm(Yn; family = Normal(), K = 1, k_folds = 3,
                                            rng = MersenneTwister(1), kw...)
    end

    # The neutral values are still accepted and change nothing.
    @testset "neutral values pass through" begin
        r0 = cv_gllvm(Yx; family = Poisson(), K = 1, k_folds = 3, rng = MersenneTwister(1))
        r1 = cv_gllvm(Yx; family = Poisson(), K = 1, k_folds = 3, rng = MersenneTwister(1),
                      X_lv = nothing, row_eff = :none)
        @test r1.loglik == r0.loglik
        @test r1.mse == r0.mse
        g0 = cv_gllvm(Yn; family = Normal(), K = 1, k_folds = 3, rng = MersenneTwister(1))
        g1 = cv_gllvm(Yn; family = Normal(), K = 1, k_folds = 3, rng = MersenneTwister(1),
                      pervar = false, disp_group = nothing, row_eff = :none)
        @test g1.loglik == g0.loglik
    end
end
