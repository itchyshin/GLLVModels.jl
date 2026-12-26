using GLLVModels, Test, Random, Distributions, TOML

# Issue #1149: residuals(fit, Y) was a MethodError for BetaBinomialFit,
# BetaBinomialGroupedFit and BetaBinomialGroupedCovFit, although predict and getLV exist.
# The reference is gllvmTMB's residuals(fit, type = "randomized_quantile") for two
# one-factor beta-binomial models, without and with a shared unit-level covariate
# (test/fixtures/gen_beta_binomial_residuals_1149.R): the conditional linear predictor and
# the CDF interval [cdf_lower, cdf_upper] of every cell. gllvmTMB has one precision per
# trait, which is group = 1:p here.

const _BB1149 = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "beta_binomial_residuals_1149.toml"))

# An RNG whose rand() is a constant: v = 0 puts every Dunn-Smyth residual at the lower end
# F(y - 1) of its interval, v just below 1 at the upper end F(y).
struct _BB1149ConstRNG <: Random.AbstractRNG
    v::Float64
end
Random.rand(r::_BB1149ConstRNG, ::Random.SamplerTrivial{Random.CloseOpen01{Float64}}) = r.v

@testset "beta-binomial residuals vs gllvmTMB (#1149)" begin
    G = GLLVModels
    p, n = _BB1149["p"], _BB1149["n"]
    mat(v) = reshape(Float64.(v), p, n)
    Φ(z) = cdf(Normal(), z)
    grp = collect(1:p)
    N = Int.(mat(_BB1149["trials"]))
    X = zeros(p, n, 1)
    for s in 1:n
        X[:, s, 1] .= _BB1149["x"][s]
    end
    lower_rng = _BB1149ConstRNG(0.0); upper_rng = _BB1149ConstRNG(prevfloat(1.0))
    pearson(y, η, Nt, φ) = (μ = 1 / (1 + exp(-η));
                            (y - Nt * μ) / sqrt(Nt * μ * (1 - μ) * (1 + (Nt - 1) / (1 + φ))))

    for key in ("plain", "cov")
        @testset "$key" begin
            s = _BB1149[key]
            Y = Int.(mat(s["y"]))
            β = Float64.(s["beta"]); Λ = reshape(Float64.(s["lambda"]), p, 1)
            φ = Float64.(s["phi"])
            ηR = mat(s["eta"]); lo = mat(s["cdf_lower"]); hi = mat(s["cdf_upper"])
            if key == "plain"
                mk = (φv, g) -> G.BetaBinomialGroupedFit(β, Λ, φv, g, G.LogitLink(), NaN, true, 0, :fisher)
                res = (f; kw...) -> residuals(f, Y; N = N, kw...)
                link = f -> predict(f, Y; N = N, type = :link)
                fJ = fit_beta_binomial_gllvm_grouped(Y; K = 1, N = N)
            else
                γ = Float64.(s["gamma"])
                mk = (φv, g) -> G.BetaBinomialGroupedCovFit(β, γ, [false], Λ, φv, g, G.LogitLink(),
                                                            NaN, true, 0, :fisher)
                res = (f; kw...) -> residuals(f, Y, X; N = N, kw...)
                link = f -> predict(f, Y, X; N = N, type = :link)
                fJ = fit_beta_binomial_gllvm_grouped_cov(Y; X = X, K = 1, N = N)
            end

            # 1. At gllvmTMB's estimates (no optimiser on the Julia side): the Laplace mode
            #    and the residual kernel alone. Measured agreement about 1e-10.
            fR = mk(φ, grp)
            @test link(fR) ≈ ηR atol = 1e-7
            @test Φ.(res(fR; rng = lower_rng)) ≈ lo atol = 1e-8
            @test Φ.(res(fR; rng = upper_rng)) ≈ hi atol = 1e-8
            z1 = res(fR; rng = MersenneTwister(1))
            @test size(z1) == (p, n) && all(isfinite, z1)
            @test all(lo .- 1e-8 .<= Φ.(z1) .<= hi .+ 1e-8)
            @test z1 == res(fR; rng = MersenneTwister(1))
            @test z1 != res(fR; rng = MersenneTwister(2))
            @test res(fR; type = :pearson) ≈ pearson.(Y, ηR, N, φ) atol = 1e-6

            # 2. End to end: Julia's own fit of the same data reaches gllvmTMB's optimum and
            #    gives the same intervals. Measured: logLik within 2e-8, ends within 2e-5.
            @test fJ.converged
            @test fJ.loglik ≈ s["loglik"] atol = 1e-5
            @test G.StatsAPI.dof(fJ) == s["df"]
            @test Φ.(res(fJ; rng = lower_rng)) ≈ lo atol = 1e-3
            @test Φ.(res(fJ; rng = upper_rng)) ≈ hi atol = 1e-3

            # 3. Shared precisions: species t reads its own group's value.
            g2 = [1, 1, 2, 2, 2]; φ2 = [φ[1], φ[4]]
            f2 = mk(φ2, g2); f2x = mk(φ2[g2], grp)
            @test res(f2; rng = MersenneTwister(7)) == res(f2x; rng = MersenneTwister(7))
            @test res(f2; type = :pearson) == res(f2x; type = :pearson)
            @test res(f2; type = :pearson) != res(fR; type = :pearson)

            # 4. mask: an unobserved cell is NaN and is not read; the latent mode is the one
            #    found under the same mask.
            mask = trues(p, n); mask[2, 3] = false; mask[5, 10] = false; mask[1, n] = false
            Ybad = copy(Y); Ybad[.!mask] .= -1            # out of support, but unobserved
            resb = key == "plain" ? ((f; kw...) -> residuals(f, Ybad; N = N, kw...)) :
                                    ((f; kw...) -> residuals(f, Ybad, X; N = N, kw...))
            rd = resb(fR; mask = mask, rng = MersenneTwister(3))
            @test isnan.(rd) == .!mask
            @test all(isfinite, rd[mask])
            Zm = key == "plain" ? getLV(fR, Y; N = N, rotate = false, mask = mask) :
                                  getLV(fR, Y, X; N = N, rotate = false, mask = mask)
            ηm = β .+ Λ * Zm' .+ (key == "plain" ? 0.0 : Float64.(s["gamma"])[1] .* X[:, :, 1])
            rp = resb(fR; mask = mask, type = :pearson)
            @test rp[mask] ≈ pearson.(Y, ηm, N, φ)[mask] atol = 1e-10
            @test count(isnan, rp) == 3

            # A new unit where trait 2 was not measured: the parameters are already fitted.
            m1 = trues(p, 1); m1[2, 1] = false
            Y1 = Y[:, 1:1]; N1 = N[:, 1:1]
            res1(; kw...) = key == "plain" ? residuals(fR, Y1; N = N1, mask = m1, kw...) :
                                             residuals(fR, Y1, X[:, 1:1, :]; N = N1, mask = m1, kw...)
            Z1 = key == "plain" ? getLV(fR, Y1; N = N1, rotate = false, mask = m1) :
                                  getLV(fR, Y1, X[:, 1:1, :]; N = N1, rotate = false, mask = m1)
            η1 = β .+ Λ * Z1' .+ (key == "plain" ? 0.0 : Float64.(s["gamma"])[1] .* X[:, 1:1, 1])
            r1 = res1(type = :pearson)
            @test isnan.(r1) == .!m1
            @test r1[m1] ≈ pearson.(Y1, η1, N1, φ)[m1] atol = 1e-10
            @test isnan.(res1(rng = MersenneTwister(3))) == .!m1

            # 5. arguments
            @test_throws ArgumentError res(fR; type = :deviance)
            @test_throws ArgumentError resb(fR)          # a count below zero at an observed cell
        end
    end

    @testset "BetaBinomialFit (one precision) equals the one-group grouped fit" begin
        s = _BB1149["plain"]
        Y = Int.(mat(s["y"]))
        β = Float64.(s["beta"]); Λ = reshape(Float64.(s["lambda"]), p, 1)
        φ = 4.5
        f1 = G.BetaBinomialFit(β, Λ, G.LogitLink(), φ, NaN, true, 0)
        fg = G.BetaBinomialGroupedFit(β, Λ, [φ], ones(Int, p), G.LogitLink(), NaN, true, 0, :fisher)
        @test predict(f1, Y; N = N, type = :link) ≈ predict(fg, Y; N = N, type = :link) atol = 1e-10
        for type in (:dunnsmyth, :pearson)
            @test residuals(f1, Y; N = N, type = type, rng = MersenneTwister(5)) ≈
                  residuals(fg, Y; N = N, type = type, rng = MersenneTwister(5)) atol = 1e-8
        end
        η = predict(f1, Y; N = N, type = :link)
        @test residuals(f1, Y; N = N, type = :pearson) ≈ pearson.(Y, η, N, φ) atol = 1e-10
        @test_throws ArgumentError residuals(f1, Y; N = N, type = :deviance)
        # default trials (all ones): a 0/1 response, as predict and getLV read it
        Y01 = Int.(Y .> N .÷ 2)
        z = residuals(f1, Y01; rng = MersenneTwister(1))
        @test size(z) == (p, n) && all(isfinite, z)
        μ = predict(f1, Y01)
        @test residuals(f1, Y01; type = :pearson) ≈ (Y01 .- μ) ./ sqrt.(μ .* (1 .- μ)) atol = 1e-10
    end
end
