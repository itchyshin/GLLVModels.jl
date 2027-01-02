using GLLVModels, Test, Random, LinearAlgebra, Statistics
using Distributions: Poisson, Binomial, NegativeBinomial

# #980: fit_phylo_glm fits a shared intercept (and covariate coefficients) plus a
# tree-correlated species effect, so the tree variance σ²_phy can be estimated. With one
# free intercept per species it was estimated at zero whatever the data were.

# Balanced ultrametric tree with 2^d tips and height 1.
function _pg980_tree(d)
    f(k, lo) = k == 0 ? "t$lo:$(1 / d)" :
               "(" * f(k - 1, lo) * "," * f(k - 1, lo + 2^(k - 1)) * "):$(1 / d)"
    return augmented_phy("(" * f(d - 1, 1) * "," * f(d - 1, 1 + 2^(d - 1)) * ");")
end

# Dense covariance of the tip effects for σ²_phy = 1.
function _pg980_tipcov(phy)
    keep = filter(i -> i != phy.root_index, 1:phy.n_total)
    lp = [(l = phy.leaf_indices[t]; phy.root_index < l ? l - 1 : l) for t in 1:phy.n_leaves]
    return inv(Matrix(phy.Q_topology[keep, keep]))[lp, lp]
end

@testset "fit_phylo_glm: shared intercept, tree variance estimated (#980)" begin
    phy = _pg980_tree(6); p = phy.n_leaves; n = 20
    L = cholesky(Symmetric(_pg980_tipcov(phy))).L
    α, γ = 0.4, 0.3

    function sim(fam, σ², seed)
        rng = MersenneTwister(seed)
        x = randn(rng, p, n)
        a = sqrt(σ²) .* (L * randn(rng, p))
        η = α .+ γ .* x .+ a
        Y = if fam === :poisson
            [rand(rng, Poisson(exp(η[t, s]))) for t in 1:p, s in 1:n]
        elseif fam === :binomial
            [rand(rng, Binomial(10, 1 / (1 + exp(-η[t, s])))) for t in 1:p, s in 1:n]
        else
            [(μ = exp(η[t, s]); rand(rng, NegativeBinomial(4.0, 4 / (4 + μ))))
             for t in 1:p, s in 1:n]
        end
        return Y, reshape(x, p, n, 1), a
    end

    @testset "Poisson recovery, two variances" begin
        est = Dict{Float64,Vector{Float64}}()
        for σ² in (0.5, 0.05)
            est[σ²] = Float64[]
            for seed in 1:5
                Y, X, a = sim(:poisson, σ², seed)
                f = fit_phylo_glm(Y, phy; X = X)
                push!(est[σ²], f.σ²_phy)
                @test f.converged
                @test σ² / 2.5 < f.σ²_phy < 2σ²
                @test abs(f.γ[1] - γ) < 0.08
                # standard error of α under this tree is about sqrt(σ² / 6)
                @test abs(f.α - α) < 3 * sqrt(σ² / 6)
                @test cor(f.β .- f.α, a) > (σ² == 0.5 ? 0.9 : 0.6)
            end
            @test abs(mean(est[σ²]) - σ²) < 0.25σ²
        end
        @test all(est[0.5] .> 3 .* est[0.05])
    end

    @testset "binomial and NB2 recovery" begin
        for (fam, σ²) in ((:binomial, 0.8), (:nb, 0.5))
            est = Float64[]
            for seed in 1:3
                Y, X, _ = sim(fam, σ², seed)
                f = fam === :binomial ?
                    fit_phylo_glm(Y, phy; X = X, family = Binomial(), N = fill(10, p, n)) :
                    fit_phylo_glm(Y, phy; X = X, family = NegativeBinomial(1.0, 0.5))
                push!(est, f.σ²_phy)
                @test f.converged
                @test abs(f.γ[1] - γ) < 0.08
                fam === :nb && @test 2.5 < f.dispersion < 6.5
            end
            @test abs(mean(est) - σ²) < 0.3σ²
        end
    end

    @testset "species values are the intercept plus the tree effect" begin
        Y, X, _ = sim(:poisson, 0.5, 1)
        f = fit_phylo_glm(Y, phy; X = X)
        # At the conditional mode the Poisson score equals the prior pull: Σ_a s = a.
        a = f.β .- f.α
        μ = exp.(f.β .+ X[:, :, 1] .* f.γ[1])
        s = vec(sum(Y .- μ; dims = 2))
        @test f.σ²_phy .* (_pg980_tipcov(phy) * s) ≈ a atol = 1e-6
        # loglik is the marginal with the shared intercept and the covariate offset
        ℓ = phylo_glm_marginal_loglik(Poisson(), Y, ones(Int, p, n), fill(f.α, p),
                                      f.σ²_phy, phy; offset = X[:, :, 1] .* f.γ[1])
        @test f.loglik ≈ ℓ atol = 1e-6
        @test dof(f) == 3                         # α, γ, σ²_phy
        @test coef(f) == f.β                      # species values, as before #980
        @test occursin("α=", sprint(show, f))
        @test occursin("γ=", sprint(show, f))
    end

    @testset "the fit does not depend on the units or origin of X" begin
        tree = _pg980_tree(4); P = tree.n_leaves; S = 8
        C = cholesky(Symmetric(_pg980_tipcov(tree))).L
        for seed in (201, 202, 203)
            rng = MersenneTwister(seed)
            z = randn(rng, P, S)
            a = sqrt(0.3) .* (C * randn(rng, P))
            Y = [rand(rng, Poisson(exp(0.4 + 0.3 * z[t, s] + a[t]))) for t in 1:P, s in 1:S]
            ref = fit_phylo_glm(Y, tree; X = reshape(z, P, S, 1))
            @test ref.converged
            for (shift, scale) in ((0.0, 1e4), (5e4, 1e4), (0.0, 1e5), (0.0, 1e-5))
                f = fit_phylo_glm(Y, tree; X = reshape(shift .+ scale .* z, P, S, 1))
                @test f.converged
                @test f.loglik ≈ ref.loglik atol = 1e-4
                @test f.σ²_phy ≈ ref.σ²_phy rtol = 1e-2
                @test f.γ[1] * scale ≈ ref.γ[1] atol = 1e-3
                @test f.α + f.γ[1] * shift ≈ ref.α atol = 1e-2
                @test f.β .+ f.γ[1] * shift ≈ ref.β atol = 1e-2
            end
        end
    end

    @testset "X and offset are checked" begin
        Y, X, _ = sim(:poisson, 0.5, 2)
        @test_throws ArgumentError fit_phylo_glm(Y, phy; X = X[:, 1:(n - 1), :])
        @test_throws ArgumentError fit_phylo_glm(Y, phy; X = fill(NaN, p, n, 1))
        # a constant column repeats the intercept
        @test_throws ArgumentError fit_phylo_glm(Y, phy; X = cat(X, ones(p, n, 1); dims = 3))
        @test_throws ArgumentError fit_phylo_glm(Y, phy; X = cat(X, 2 .* X; dims = 3))
        @test_throws ArgumentError fit_phylo_glm(Y, phy; X = cat(1e5 .* X, fill(0.1, p, n, 1); dims = 3))
        @test_throws ArgumentError fit_phylo_glm(Y, phy; X = zeros(p, n, 1))
        @test_throws ArgumentError phylo_glm_marginal_loglik(Poisson(), Y, ones(Int, p, n),
            zeros(p), 0.5, phy; offset = zeros(p, n - 1))
    end
end

# Reference values: gllvmTMB 0.8.0, poisson(), tree covariance C of the same tree (height 1):
#   value ~ 1 [+ x] + phylo_indep(0 + trait | species, common = TRUE, vcv = C)
# with one trait level, unit = "site", cluster = "species".
@testset "fit_phylo_glm agrees with gllvmTMB (#980)" begin
    phy = _pg980_tree(4)
    Y = [4 2 2 3 0 4;
         1 1 2 3 6 2;
         2 3 0 1 2 3;
         6 2 2 3 1 4;
         7 2 2 2 6 0;
         1 4 5 6 2 3;
         4 12 1 7 4 3;
         2 3 3 1 0 0;
         0 4 2 0 3 1;
         1 3 2 1 0 2;
         4 2 3 4 12 4;
         5 1 3 6 2 1;
         3 6 3 2 0 6;
         10 2 3 3 6 4;
         8 5 4 1 6 4;
         4 3 1 5 3 11]
    x = [1.432 0.021 -0.718 -0.47 0.139 0.175;
         -1.133 -1.52 -0.884 -0.231 1.503 -0.327;
         -2.197 -0.926 0.069 -0.093 -0.327 0.188;
         -0.453 -1.479 -1.305 -0.094 -1.776 0.773;
         0.183 -0.854 0.18 -1.3 0.671 -0.114;
         0.172 0.951 0.303 0.3 0.486 -0.771;
         -0.762 0.157 -0.109 -0.054 -1.116 -0.12;
         -0.505 0.921 1.827 -1.01 0.888 0.217;
         -0.772 -0.087 -0.095 -1.49 0.169 -0.798;
         0.179 0.589 1.351 -1.024 -0.15 0.622;
         0.228 -0.363 -0.19 -0.592 2.205 0.328;
         0.599 0.854 0.556 2.503 -0.945 0.016;
         -0.384 0.505 1.17 -0.975 0.169 0.066;
         0.413 -1.887 -1.296 -0.149 0.709 -1.165;
         0.79 -1.068 -1.355 0.478 0.531 1.097;
         -1.452 0.274 -1.39 -0.354 -0.45 1.994]

    f0 = fit_phylo_glm(Y, phy; g_tol = 1e-7)
    @test f0.converged
    @test f0.α ≈ 1.120162931 atol = 1e-5
    @test f0.σ²_phy ≈ 0.1399765 atol = 1e-5
    @test f0.loglik ≈ -214.61407842 atol = 1e-5

    f1 = fit_phylo_glm(Y, phy; X = reshape(x, 16, 6, 1), g_tol = 1e-7)
    @test f1.converged
    @test f1.α ≈ 1.0946695927 atol = 1e-5
    @test f1.γ[1] ≈ 0.3743747191 atol = 1e-5
    @test f1.σ²_phy ≈ 0.2253643 atol = 1e-5
    @test f1.loglik ≈ -197.74067307 atol = 1e-5
    # gllvmTMB's species effects
    u = [-0.175206, -0.101242, -0.156148, 0.084261, 0.078768, 0.050791, 0.412557, -0.343695,
         -0.359754, -0.513136, 0.173272, -0.173108, 0.146534, 0.462930, 0.334078, 0.352063]
    @test f1.β .- f1.α ≈ u atol = 1e-5
end
