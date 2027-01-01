using GLLVModels, Test, Random, Distributions, TOML

# Issue #1149: residuals(fit, Y) was a MethodError for RowEffectFit and RowRandomFit,
# although predict and getLV exist. The reference is gllvmTMB's
# residuals(fit, type = "randomized_quantile") for two one-factor Poisson models with a
# community row effect, fixed (value ~ 0 + trait + site + latent(...)) and random
# (value ~ 0 + trait + (1 | unit) + latent(...)); see
# test/fixtures/gen_row_residuals_1149.R. It gives the conditional linear predictor and the
# CDF interval [cdf_lower, cdf_upper] of every cell. The other families these fits accept
# share one dispersion across traits, which gllvmTMB does not fit, so they are checked
# against the family CDF and variance at the fit's own fitted means.

const _RW1149 = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "row_residuals_1149.toml"))

# An RNG whose rand() is a constant: v = 0 puts every Dunn-Smyth residual at the lower end
# F(y - 1) of its interval, v just below 1 at the upper end F(y).
struct _RW1149ConstRNG <: Random.AbstractRNG
    v::Float64
end
Random.rand(r::_RW1149ConstRNG, ::Random.SamplerTrivial{Random.CloseOpen01{Float64}}) = r.v

@testset "row-effect fit residuals vs gllvmTMB (#1149)" begin
    G = GLLVModels
    p, n = _RW1149["p"], _RW1149["n"]
    mat(v) = reshape(Float64.(v), p, n)
    Φ(z) = cdf(Normal(), z)
    Y = Int.(mat(_RW1149["y"]))
    lower_rng = _RW1149ConstRNG(0.0); upper_rng = _RW1149ConstRNG(prevfloat(1.0))

    for key in ("fixed", "random")
        @testset "Poisson, $key row effect" begin
            s = _RW1149[key]
            β = Float64.(s["beta"]); Λ = reshape(Float64.(s["lambda"]), p, 1)
            ηR = mat(s["eta"]); lo = mat(s["cdf_lower"]); hi = mat(s["cdf_upper"])
            if key == "fixed"
                fR = G.RowEffectFit(Poisson(), β, Float64.(s["rho"]), Λ, NaN, G.LogLink(), NaN, true, 0)
                fJ = fit_roweffect_gllvm(Y; family = Poisson(), K = 1)
            else
                fR = G.RowRandomFit(Poisson(), β, Λ, s["sigma_row"], NaN, G.LogLink(), NaN, true, 0)
                fJ = fit_row_random_gllvm(Y; family = Poisson(), K = 1)
            end

            # 1. At gllvmTMB's estimates (no optimiser on the Julia side): the Laplace mode
            #    and the residual kernel alone. Measured agreement about 1e-10.
            @test predict(fR, Y; type = :link) ≈ ηR atol = 1e-7
            @test Φ.(residuals(fR, Y; rng = lower_rng)) ≈ lo atol = 1e-8
            @test Φ.(residuals(fR, Y; rng = upper_rng)) ≈ hi atol = 1e-8
            z1 = residuals(fR, Y; rng = MersenneTwister(1))
            @test size(z1) == (p, n) && all(isfinite, z1)
            @test all(lo .- 1e-8 .<= Φ.(z1) .<= hi .+ 1e-8)
            @test z1 == residuals(fR, Y; rng = MersenneTwister(1))
            @test z1 != residuals(fR, Y; rng = MersenneTwister(2))
            @test residuals(fR, Y; type = :pearson) ≈ (Y .- exp.(ηR)) ./ sqrt.(exp.(ηR)) atol = 1e-6
            @test_throws ArgumentError residuals(fR, Y; type = :deviance)
            @test_throws ArgumentError residuals(fR, Y .- 1)      # a count below zero

            # 2. End to end: Julia's own fit of the same data reaches gllvmTMB's optimum and
            #    gives the same intervals. Measured: logLik within 1e-8, ends within 1e-5.
            @test fJ.converged
            @test fJ.loglik ≈ s["loglik"] atol = 1e-5
            @test G.StatsAPI.dof(fJ) == s["df"]
            @test Φ.(residuals(fJ, Y; rng = lower_rng)) ≈ lo atol = 1e-3
            @test Φ.(residuals(fJ, Y; rng = upper_rng)) ≈ hi atol = 1e-3
        end
    end

    @testset "other families: the single-family formulas at the fit's own fitted means" begin
        s = _RW1149["fixed"]
        Λ = reshape(Float64.(s["lambda"]), p, 1); ρ = 0.5 .* Float64.(s["rho"])
        rng = MersenneTwister(20261218)
        N5 = fill(5, p, n)
        cases = (
            (fam = NegativeBinomial(), link = G.LogLink(), β = fill(1.0, p), d = 3.0, N = nothing,
             Y = Y,
             dist = (μ, d, Nt) -> NegativeBinomial(d, d / (d + μ)),
             var = (μ, d, Nt) -> μ + μ^2 / d, mean = (μ, Nt) -> μ, discrete = true),
            (fam = Binomial(), link = G.LogitLink(), β = fill(0.2, p), d = NaN, N = N5,
             Y = rand(rng, 0:5, p, n),
             dist = (μ, d, Nt) -> Binomial(Nt, μ),
             var = (μ, d, Nt) -> Nt * μ * (1 - μ), mean = (μ, Nt) -> Nt * μ, discrete = true),
            (fam = Gamma(), link = G.LogLink(), β = fill(0.5, p), d = 4.0, N = nothing,
             Y = 0.2 .+ 3 .* rand(rng, p, n),
             dist = (μ, d, Nt) -> Gamma(d, μ / d),
             var = (μ, d, Nt) -> μ^2 / d, mean = (μ, Nt) -> μ, discrete = false),
            (fam = Beta(), link = G.LogitLink(), β = fill(-0.1, p), d = 9.0, N = nothing,
             Y = 0.05 .+ 0.9 .* rand(rng, p, n),
             dist = (μ, d, Nt) -> Beta(μ * d, (1 - μ) * d),
             var = (μ, d, Nt) -> μ * (1 - μ) / (1 + d), mean = (μ, Nt) -> μ, discrete = false),
        )
        for c in cases, kind in (:fixed, :random)
            f = kind === :fixed ?
                G.RowEffectFit(c.fam, c.β, ρ, Λ, c.d, c.link, NaN, true, 0) :
                G.RowRandomFit(c.fam, c.β, Λ, 0.4, c.d, c.link, NaN, true, 0)
            @testset "$(nameof(typeof(c.fam))), $kind" begin
                kw = c.N === nothing ? (;) : (; N = c.N)
                μ = predict(f, c.Y; kw...)
                Nm = c.N === nothing ? ones(Int, p, n) : c.N
                @test residuals(f, c.Y; type = :pearson, kw...) ≈
                      (c.Y .- c.mean.(μ, Nm)) ./ sqrt.(c.var.(μ, c.d, Nm)) atol = 1e-10
                D = c.dist.(μ, c.d, Nm)
                zl = residuals(f, c.Y; rng = lower_rng, kw...)
                zu = residuals(f, c.Y; rng = upper_rng, kw...)
                if c.discrete
                    @test Φ.(zl) ≈ cdf.(D, c.Y .- 1) atol = 1e-10
                    @test Φ.(zu) ≈ cdf.(D, c.Y) atol = 1e-10
                else
                    @test zl == zu                              # continuous CDF: no draw
                    @test Φ.(zl) ≈ cdf.(D, c.Y) atol = 1e-10
                end
                @test all(isfinite, residuals(f, c.Y; rng = MersenneTwister(1), kw...))
            end
        end
        # more successes than trials at an observed cell
        fb = G.RowEffectFit(Binomial(), fill(0.2, p), ρ, Λ, NaN, G.LogitLink(), NaN, true, 0)
        @test_throws ArgumentError residuals(fb, fill(6, p, n); N = N5)
        # a family the row-effect residuals do not cover is refused by name
        fe = G.RowEffectFit(Exponential(), fill(0.5, p), ρ, Λ, NaN, G.LogLink(), NaN, true, 0)
        @test_throws ArgumentError residuals(fe, 0.2 .+ rand(rng, p, n))
    end
end
