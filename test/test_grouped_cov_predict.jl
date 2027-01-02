using GLLVModels, Test, Random, Distributions, StatsModels

# Issue #1529: Beta/Gamma/Ordinal grouped @formula covariate fits lacked predict.

@testset "#1529 grouped cov in-sample predict(fit, Y, X)" begin
  Random.seed!(11271127)
  p, n = 5, 30
  x = collect(range(-1.0, 1.0; length = n))
  data = (x = x,)

  mm, _ = GLLVModels._build_site_modelmatrix(@formula(y ~ 1 + x).rhs, data)
  X = zeros(p, n, size(mm, 2))
  for k in axes(mm, 2), s in 1:n, t in 1:p
    X[t, s, k] = mm[s, k]
  end

  Yβ = [clamp(rand(Beta(2, 5)) + 0.05 * x[s], 1e-4, 1 - 1e-4) for t in 1:p, s in 1:n]
  fitβ = gllvm(@formula(y ~ 1 + x), Yβ, data; family = Beta(), K = 1, iterations = 400)
  @test fitβ isa BetaGroupedCovFit
  μβ = predict(fitβ, Yβ, X)
  @test size(μβ) == (p, n)
  @test all(0 .< μβ .< 1)
  @test fitted(fitβ, Yβ, X) == μβ
  Lβ = predict(fitβ, Yβ, X; type = :link)
  @test size(Lβ) == (p, n)
  @test size(predict(fitβ, X)) == (p, n)

  Yg = [rand(Gamma(2, 2.0)) for t in 1:p, s in 1:n]
  fitγ = gllvm(@formula(y ~ 1 + x), Yg, data; family = Gamma(), K = 1, iterations = 400)
  @test fitγ isa GammaGroupedCovFit
  μg = predict(fitγ, Yg, X)
  @test size(μg) == (p, n)
  @test all(μg .> 0)
  @test fitted(fitγ, Yg, X) == μg
  @test size(predict(fitγ, X)) == (p, n)

  Yo = [rand(1:4) for t in 1:p, s in 1:n]
  fito = gllvm(@formula(y ~ 1 + x), Yo, data; family = Ordinal(), K = 1, iterations = 500)
  @test fito isa OrdinalPerTraitCovFit
  cls = predict(fito, Yo, X)
  @test size(cls) == (p, n)
  @test all(1 .<= cls .<= 4)
  @test predict(fito, Yo, X; type = :response) == cls
  P = predict(fito, Yo, X; type = :prob)
  @test size(P) == (p, n, 4)
  @test size(predict(fito, X)) == (p, n)

  # Masked cells are not a category. The probability array already leaves them
  # at 0; class, response, and fitted must do the same and agree with each other.
  mask = trues(p, n)
  mask[1, 1] = false
  mask[2, 3] = false
  cls_m = predict(fito, Yo, X; type = :class, mask = mask)
  @test all(iszero, cls_m[.!mask])
  @test all(1 .<= cls_m[mask] .<= 4)
  @test predict(fito, Yo, X; type = :response, mask = mask) == cls_m
  @test fitted(fito, Yo, X; mask = mask) == cls_m

  Ynb = [rand(NegativeBinomial(5, 0.4)) for t in 1:p, s in 1:n]
  fitnb = gllvm(@formula(y ~ 1 + x), Ynb, data; family = NegativeBinomial(), K = 1, iterations = 400)
  @test size(predict(fitnb, Ynb, X)) == (p, n)
end
# Issue #2339: the missing-X text must name only calls that exist.
@testset "#2339 grouped cov missing-X text names calls that run" begin
  Random.seed!(2339)
  p, n = 4, 30
  x = collect(range(-1.0, 1.0; length = n))
  data = (x = x,)
  X = zeros(p, n, 1)
  for s in 1:n, t in 1:p
    X[t, s, 1] = x[s]
  end

  cases = (
    (BetaGroupedCovFit, Beta(), [rand(Beta(2, 5)) for t in 1:p, s in 1:n]),
    (GammaGroupedCovFit, Gamma(), [rand(Gamma(2, 2.0)) for t in 1:p, s in 1:n]),
    (OrdinalPerTraitCovFit, Ordinal(), [rand(1:4) for t in 1:p, s in 1:n]),
  )
  docs = Base.Docs.meta(GLLVModels)[Base.Docs.Binding(GLLVModels, :predict)].docs

  for (T, family, Y) in cases
    fit = gllvm(@formula(y ~ 1 + x), Y, data; family = family, K = 1, iterations = 50)
    @test fit isa T

    for call in (() -> predict(fit, Y), () -> predict(fit, Y; X = nothing))
      err = try
        call()
        nothing
      catch e
        e
      end
      @test err isa ArgumentError
      msg = sprint(showerror, err)
      @test !occursin("residuals", msg)
      named = [String(m[1]) for m in eachmatch(r"(\w+)\(fit, Y, X\)", msg)]
      @test named == ["getLV", "predict", "fitted"]
      for name in named
        f = getfield(GLLVModels, Symbol(name))
        @test size(f(fit, Y, X), 1) > 0
      end
    end

    # Keyword `predict(fit, Y; X = nothing)` docstring.
    text = [join(d.text) for (sig, d) in docs
            if sig <: Tuple{T, AbstractMatrix} && occursin("X = nothing", join(d.text))]
    @test length(text) == 1
    @test !occursin("residuals", only(text))
    @test occursin("getLV(fit, Y, X)", only(text))
  end
end
