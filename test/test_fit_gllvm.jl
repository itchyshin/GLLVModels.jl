using GLLVModels, Test, Distributions, Random

@testset "fit_gllvm — unified family dispatch" begin
    Random.seed!(7)
    p, n, K = 5, 120, 2

    # Normal() dispatches to the Gaussian fitter with one intercept per trait
    Yg = 0.7 .* randn(p, K) * randn(K, n) .+ 0.5 .* randn(p, n)
    f1 = fit_gllvm(Yg; family = Normal(), K = K)
    f2 = fit_gaussian_gllvm(Yg; K = K, X = GLLVModels._trait_intercept_design(p, n))
    @test f1 isa GllvmFit
    @test f1.logLik ≈ f2.logLik

    # Binomial() dispatches to the binomial fitter (identical result)
    Λ = 1.0 .* randn(p, 1); β = 0.3 .* randn(p)
    η = β .+ Λ * randn(1, n)
    Yb = Int.(rand(p, n) .< 1 ./ (1 .+ exp.(-η)))
    b1 = fit_gllvm(Yb; family = Binomial(), K = 1)
    b2 = fit_binomial_gllvm(Yb; K = 1)
    @test b1 isa BinomialFit
    @test b1.loglik ≈ b2.loglik
    @test b1.link isa LogitLink            # default link

    # an explicit link flows through
    b3 = fit_gllvm(Yb; family = Binomial(), K = 1, link = ProbitLink())
    @test b3.link isa ProbitLink

    # Poisson() now dispatches to the Poisson fitter
    Yc = [rand(0:5) for _ in 1:p, _ in 1:n]
    @test fit_gllvm(Yc; family = Poisson(), K = 1) isa PoissonFit

    # NB2 public default is one shared r since #615; per-species r is opt-in
    @test fit_gllvm(Yc; family = NegativeBinomial(), K = 1) isa NBFit
    @test fit_gllvm(Yc; family = NegativeBinomial(), K = 1, disp_group = :species) isa NBGroupedFit

    # Beta() public default is per-species precision (proportions in (0,1))
    Yp = clamp.(rand(p, n), 1e-3, 1 - 1e-3)
    @test fit_gllvm(Yp; family = Beta(), K = 1) isa BetaGroupedFit

    # Gamma() now dispatches to fit_gamma_gllvm
    Ypos = abs.(randn(p, n)) .+ 0.1
    @test fit_gllvm(Ypos; family = Gamma(), K = 1) isa GammaFit

    # a still-unimplemented family → clear error
    @test_throws ArgumentError fit_gllvm(Yb; family = Geometric(), K = 1)
end

@testset "fit_gllvm / gllvm refuse Binomial(n>1) without N (#1523)" begin
    using StatsModels: @formula
    Random.seed!(1523)
    p, n = 4, 40
    Y01 = [Int(rand() < 0.5) for _ in 1:p, _ in 1:n]            # all 0/1: the silent case
    Ycnt = [rand(0:10) for _ in 1:p, _ in 1:n]
    dat = (z = zeros(n),)
    for Y in (Y01, Ycnt)
        e1 = try; fit_gllvm(Y; family = Binomial(10), K = 1); nothing; catch e; e; end
        @test e1 isa ArgumentError
        @test occursin("N = fill(10", e1.msg)
        e2 = try; gllvm(@formula(y ~ 1), Y, dat; family = Binomial(10), K = 1); nothing; catch e; e; end
        @test e2 isa ArgumentError
        @test occursin("N = fill(10", e2.msg)
    end
    # the trial matrix route and the one-trial spellings are unchanged
    fits = [fit_gllvm(Y01; family = f, K = 1, iterations = 60) for f in (Binomial(), Binomial(1), Binomial(1, 0.5))]
    @test fits[1].loglik == fits[2].loglik == fits[3].loglik
    @test fit_gllvm(Ycnt; family = Binomial(), K = 1, N = fill(10, p, n), iterations = 60) isa BinomialFit
    @test gllvm(@formula(y ~ 1), Ycnt, dat; family = Binomial(), K = 1, N = fill(10, p, n), iterations = 60) isa BinomialFit
end
