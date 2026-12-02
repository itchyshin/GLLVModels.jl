using Random, Distributions, Test
using GLLVModels

@testset "issue #1250 X_lv must be finite" begin
    rng = MersenneTwister(11)
    p, n = 6, 80
    xl = randn(rng, n)
    z = 0.7 .* xl .+ 0.5 .* randn(rng, n)
    lam = [0.8, 0.6, -0.5, 0.7, 0.3, -0.4]
    mu = exp.(0.5 .+ lam * z')
    Y = [rand(rng, Poisson(mu[t, s])) for t in 1:p, s in 1:n]
    Xlv = reshape(copy(xl), n, 1)
    fit_poisson_gllvm(Y; K = 1, X_lv = Xlv)  # baseline
  Xlv[5, 1] = NaN
  @test_throws ArgumentError fit_poisson_gllvm(Y; K = 1, X_lv = Xlv)
  err = try
      fit_poisson_gllvm(Y; K = 1, X_lv = Xlv)
      ""
  catch e
      sprint(showerror, e)
  end
    @test occursin("X_lv", err)
    @test occursin("fit_poisson_gllvm", err)
end