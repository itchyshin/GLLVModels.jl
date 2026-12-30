# `K = true` or `false` (also as `num_lv`) is refused on every route of `fit_gllvm` and
# `gllvm`, not read as 1 or 0. test/test_k_bool_phylo_error_order_1291.jl has the
# single-family case (refs #1291, #1294).
using GLLVModels, Test, Distributions, Random, StatsModels

@testset "Bool K is refused on every route (#1294)" begin
    rng = MersenneTwister(1)
    p, n = 4, 30
    Y = rand(rng, 0:5, p, n)
    Ym = rand(rng, 1:3, 1, n)
    mixed = [Poisson(), Poisson(), NegativeBinomial(), NegativeBinomial()]
    refused(f, caller, K) = @test_throws ArgumentError(
        "$caller: K must be a non-negative integer (got K = $K of type Bool)") f()
    for K in (true, false)
        refused(() -> fit_gllvm(Y; family = Poisson(), K = K), "fit_gllvm", K)
        refused(() -> fit_gllvm(Y; family = Poisson(), num_lv = K), "fit_gllvm", K)
        refused(() -> gllvm(@formula(y ~ 1), Y, (;); family = Poisson(), K = K), "gllvm", K)
        # one family per row of Y
        refused(() -> fit_gllvm(Y; family = mixed, K = K), "fit_gllvm", K)
        refused(() -> fit_gllvm(Y; family = mixed, num_lv = K), "fit_gllvm", K)
        # Multinomial takes K = 0 only, and `false == 0`
        refused(() -> fit_gllvm(Ym; family = GLLVModels.Multinomial(), K = K), "fit_gllvm", K)
    end
    # an ordinary integer still reaches each fitter
    @test fit_gllvm(Y; family = Poisson(), K = 1, iterations = 2) isa PoissonFit
    @test gllvm(@formula(y ~ 1), Y, (;); family = Poisson(), K = 1, iterations = 2) isa PoissonFit
    @test size(fit_gllvm(Y; family = mixed, K = 1, iterations = 2).Λ) == (p, 1)
    @test size(fit_gllvm(Y; family = mixed, K = 0, iterations = 2).Λ) == (p, 0)
    @test fit_gllvm(Ym; family = GLLVModels.Multinomial(), K = 0) isa GLLVModels.MultinomialFit
end

@testset "per-column families: a wrong K names K (#1294)" begin
    Y = rand(MersenneTwister(2), 0:5, 2, 10)
    for K in (-1, 1.0)
        e = try fit_gllvm(Y; family = [Poisson(), NegativeBinomial()], K = K); nothing catch e; e end
        @test e isa ArgumentError
        @test startswith(e.msg, "fit_gllvm: K must be a non-negative integer")
    end
end
