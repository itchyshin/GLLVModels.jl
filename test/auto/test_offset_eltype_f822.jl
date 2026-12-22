using GLLVModels, Test, Random, Distributions

# An offset whose element type is not Float64 (BigFloat, Rational, integers, Float32). The
# engines work in Float64, and most routes converted such an offset somewhere downstream, but
# the Lognormal and zero-inflated routes carried a BigFloat offset into a LAPACK
# eigen-decomposition and ended in a raw MethodError. The offset is now converted once, where
# it is normalised, so every route sees the same Float64 matrix.
@testset "offset element type is converted once (f8-22)" begin
    G = GLLVModels
    Random.seed!(2216)
    p, n = 4, 30
    z = randn(n); lam = [0.7, -0.5, 0.4, 0.3]
    Oi = rand(-1:1, p, n)                       # integer-valued, so every type holds it exactly
    eta = 0.5 .+ lam * z' .+ Oi
    Ypois = [rand(Poisson(exp(eta[t, s]))) for t in 1:p, s in 1:n]
    Yzip  = [rand() < 0.25 ? 0 : Ypois[t, s] for t in 1:p, s in 1:n]
    Ylogn = exp.(eta .+ 0.4 .* randn(p, n))
    Ygam  = [rand(Gamma(3.0, exp(eta[t, s]) / 3.0)) for t in 1:p, s in 1:n]
    ll(f) = hasproperty(f, :loglik) ? f.loglik : f.logLik

    @testset "the normaliser returns Float64" begin
        for Ov in (BigFloat.(Oi), Oi .// 1, Oi, Float32.(Oi), Int8.(Oi))
            N = G._normalize_offset(Ov, p, n)
            @test N isa Matrix{Float64}
            @test N == Oi
        end
        @test G._normalize_offset(big"0.5", p, n) isa Matrix{Float64}
        @test G._normalize_offset(1 // 2, p, n) == fill(0.5, p, n)
        @test G._normalize_offset(BigFloat.(Oi[:, 1]), p, n) == repeat(Float64.(Oi[:, 1]), 1, n)
        @test G._normalize_offset(BigFloat.(Oi[1:1, :]), p, n) == repeat(Float64.(Oi[1:1, :]), p, 1)
        # a Float64 matrix is still returned as given, and non-finite values are still refused
        Of = Float64.(Oi)
        @test G._normalize_offset(Of, p, n) === Of
        @test_throws ArgumentError G._normalize_offset(BigFloat(Inf), p, n)
        @test_throws ArgumentError G._normalize_offset(fill(1 // 0, p, n), p, n; Y = Ypois)
    end

    routes = [("Lognormal", Ylogn, G.Lognormal()), ("ZIPoisson", Yzip, G.ZIPoisson()),
              ("Poisson", Ypois, Poisson()), ("Gamma", Ygam, Gamma()), ("Normal", log.(Ylogn), Normal())]
    @testset "fit: $label" for (label, Y, fam) in routes
        ref = fit_gllvm(Y; family = fam, K = 1, offset = Float64.(Oi))
        for Ov in (BigFloat.(Oi), Oi .// 1, Oi)
            f = fit_gllvm(Y; family = fam, K = 1, offset = Ov)
            @test ll(f) isa Float64
            @test ll(f) ≈ ll(ref) atol = 1e-8
        end
        refs = fit_gllvm(Y; family = fam, K = 1, offset = 0.5)
        @test ll(fit_gllvm(Y; family = fam, K = 1, offset = big"0.5")) ≈ ll(refs) atol = 1e-8
        @test ll(fit_gllvm(Y; family = fam, K = 1, offset = 1 // 2)) ≈ ll(refs) atol = 1e-8
    end
end
