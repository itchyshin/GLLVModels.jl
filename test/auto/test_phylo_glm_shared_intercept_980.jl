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
        @test occursin("α=", sprint(show, f))
        @test occursin("γ=", sprint(show, f))
    end

    @testset "X and offset are checked" begin
        Y, X, _ = sim(:poisson, 0.5, 2)
        @test_throws ArgumentError fit_phylo_glm(Y, phy; X = X[:, 1:(n - 1), :])
        @test_throws ArgumentError fit_phylo_glm(Y, phy; X = fill(NaN, p, n, 1))
        # a constant column repeats the intercept
        @test_throws ArgumentError fit_phylo_glm(Y, phy; X = cat(X, ones(p, n, 1); dims = 3))
        @test_throws ArgumentError fit_phylo_glm(Y, phy; X = cat(X, 2 .* X; dims = 3))
        @test_throws ArgumentError phylo_glm_marginal_loglik(Poisson(), Y, ones(Int, p, n),
            zeros(p), 0.5, phy; offset = zeros(p, n - 1))
    end
end
