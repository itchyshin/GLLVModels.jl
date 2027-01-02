using GLLVModels, Test, Random, Distributions

# A `BigFloat` / `BigInt` response matrix holds ordinary values, so the fitters accept it:
# `_ordinary_response` converts it to `Float64` / `Int` at the top of each public fitter.
# On main every one of these ended in a raw LAPACK `MethodError` (`svd!`, `eigen!`,
# `symmetric_type(::Type{Any})`).
@testset "BigFloat / BigInt response matrix" begin
    @testset "_ordinary_response" begin
        Yf = [1.5 2.0; 0.5 3.0]
        Yi = [1 2; 0 3]
        @test GLLVModels._ordinary_response(Yf) === Yf     # ordinary Y: same object, no copy
        @test GLLVModels._ordinary_response(Yi) === Yi
        @test GLLVModels._ordinary_response(big.(Yf)) == Yf
        @test eltype(GLLVModels._ordinary_response(big.(Yf))) === Float64
        @test eltype(GLLVModels._ordinary_response(big.(Yi))) === Int
        Ym = Matrix{Union{Missing, BigFloat}}(big.(Yf)); Ym[1, 2] = missing
        o = GLLVModels._ordinary_response(Ym)
        @test eltype(o) === Union{Missing, Float64} && ismissing(o[1, 2]) && o[2, 2] == 3.0
        e = try GLLVModels._ordinary_response(BigInt[1 2; 3 big(2)^70]; caller = "f"); nothing
            catch err; err end
        @test e isa ArgumentError && occursin("Y[2, 2]", e.msg) && occursin("BigInt", e.msg)
        e = try GLLVModels._ordinary_response(BigFloat[1 2; 3 big(10.0)^400]; caller = "f"); nothing
            catch err; err end
        @test e isa ArgumentError && occursin("Y[2, 2]", e.msg) && occursin("too large", e.msg)
        @test isequal(GLLVModels._ordinary_response(BigFloat[1 2; 3 NaN]), [1.0 2.0; 3.0 NaN])
    end

    ll(f) = hasproperty(f, :loglik) ? f.loglik : f.logLik   # Gaussian fits name it logLik
    Random.seed!(1215)
    p, n = 5, 40
    z = randn(n)
    lam = [0.6, -0.4, 0.5, 0.3, -0.5]
    eta = 0.5 .+ lam * z'
    Yg = eta .+ 0.3 .* randn(p, n)
    Yc = [rand(Poisson(exp(eta[t, i]))) for t in 1:p, i in 1:n]
    Yn = [rand(NegativeBinomial(3.0, 3.0 / (3.0 + exp(eta[t, i])))) for t in 1:p, i in 1:n]
    Yb = [rand() < 1 / (1 + exp(-eta[t, i])) ? 1 : 0 for t in 1:p, i in 1:n]
    Yp = round.([rand(Gamma(2.0, exp(eta[t, i]) / 2.0)) for t in 1:p, i in 1:n] .+ 0.01; digits = 2)
    Yu = clamp.(round.(1 ./ (1 .+ exp.(-eta .+ 0.5 .* randn(p, n))); digits = 3), 0.01, 0.99)
    Yo = [clamp(1 + (eta[t, i] + 0.5 * randn() > 0.5) + (eta[t, i] + 0.5 * randn() > 1.5), 1, 3)
          for t in 1:p, i in 1:n]
    Yz = [rand() < 0.3 ? 0 : Yc[t, i] for t in 1:p, i in 1:n]
    Yzn = [rand() < 0.3 ? 0 : Yn[t, i] for t in 1:p, i in 1:n]

    fitters = [
        ("fit_gaussian_gllvm", Y -> fit_gaussian_gllvm(Y; K = 1), Yg),
        ("fit_gllvm, Normal", Y -> fit_gllvm(Y; family = Normal(), K = 1), Yg),
        ("fit_gllvm, Poisson", Y -> fit_gllvm(Y; family = Poisson(), K = 1), Yc),
        ("fit_poisson_gllvm", Y -> fit_poisson_gllvm(Y; K = 1), Yc),
        ("fit_nb_gllvm", Y -> fit_nb_gllvm(Y; K = 1), Yn),
        ("fit_binomial_gllvm", Y -> fit_binomial_gllvm(Y; K = 1), Yb),
        ("fit_gamma_gllvm", Y -> fit_gamma_gllvm(Y; K = 1), Yp),
        ("fit_exponential_gllvm", Y -> fit_exponential_gllvm(Y; K = 1), Yp),
        ("fit_beta_gllvm", Y -> fit_beta_gllvm(Y; K = 1), Yu),
        ("fit_ordinal_gllvm", Y -> fit_ordinal_gllvm(Y; K = 1), Yo),
        ("fit_zip_gllvm", Y -> fit_zip_gllvm(Y; K = 1), Yz),
        ("fit_zinb_gllvm", Y -> fit_zinb_gllvm(Y; K = 1), Yzn),
    ]
    for (name, f, Y0) in fitters
        @testset "$name" begin
            ref = f(Y0)
            got = f(big.(Y0))
            @test isfinite(ll(ref))
            @test abs(ll(got) - ll(ref)) < 1e-10
        end
    end

    @testset "missing is kept" begin
        Ym = Matrix{Union{Missing, Float64}}(Yg); Ym[2, 3] = missing
        Yb2 = Matrix{Union{Missing, BigFloat}}(Ym)
        @test abs(ll(fit_gaussian_gllvm(Yb2; K = 1)) - ll(fit_gaussian_gllvm(Ym; K = 1))) < 1e-10
    end

    @testset "named errors" begin
        Ybad = big.(Yc); Ybad[1, 1] = big(2)^70
        e = try fit_poisson_gllvm(Ybad; K = 1); nothing catch err; err end
        @test e isa ArgumentError && occursin("fit_poisson_gllvm", e.msg)
    end

    @testset "NaN is treated as in a Float64 response" begin
        Ynan = copy(Yp); Ynan[1, 1] = NaN
        message(Y) = try fit_gamma_gllvm(Y; K = 1); nothing catch err; sprint(showerror, err) end
        @test message(Ynan) !== nothing
        @test message(big.(Ynan)) == message(Ynan)
        mask = trues(p, n); mask[1, 1] = false
        ref = fit_gamma_gllvm(Ynan; K = 1, mask)
        @test isfinite(ref.loglik)
        @test abs(fit_gamma_gllvm(big.(Ynan); K = 1, mask).loglik - ref.loglik) < 1e-10
    end
end
