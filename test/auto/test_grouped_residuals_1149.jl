using GLLVModels, Test, Random, Distributions, TOML

# Issue #1149: residuals(fit, Y) was a MethodError for GammaGroupedFit, BetaGroupedFit and
# NB1GroupedFit, although predict and getLV exist. The reference is gllvmTMB's
# residuals(fit, type = "randomized_quantile") for the same three one-factor models
# (test/fixtures/gen_grouped_residuals_1149.R): the conditional linear predictor, the
# family CDF interval [cdf_lower, cdf_upper] of every cell and, for the two continuous
# families, the normal-scale residual. gllvmTMB has one dispersion per trait, which is
# group = 1:p here.

const _GR1149 = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "grouped_residuals_1149.toml"))

# An RNG whose rand() is a constant: v = 0 puts every Dunn-Smyth residual at the lower end
# F(y - 1) of its interval, v just below 1 at the upper end F(y).
struct _GR1149ConstRNG <: Random.AbstractRNG
    v::Float64
end
Random.rand(r::_GR1149ConstRNG, ::Random.SamplerTrivial{Random.CloseOpen01{Float64}}) = r.v

@testset "grouped Gamma / Beta / NB1 residuals vs gllvmTMB (#1149)" begin
    G = GLLVModels
    p, n = _GR1149["p"], _GR1149["n"]
    mat(v) = reshape(Float64.(v), p, n)
    Φ(z) = cdf(Normal(), z)
    grp = collect(1:p)
    cases = (
        (key = "gamma", fitter = fit_gamma_gllvm_grouped, yconv = identity,
         make = (β, Λ, d, g) -> G.GammaGroupedFit(β, Λ, d, g, G.LogLink(), NaN, true, 0),
         pearson = (y, η, d) -> (y - exp(η)) / sqrt(exp(η)^2 / d)),
        (key = "beta", fitter = fit_beta_gllvm_grouped, yconv = identity,
         make = (β, Λ, d, g) -> G.BetaGroupedFit(β, Λ, d, g, G.LogitLink(), NaN, true, 0),
         pearson = (y, η, d) -> (m = 1 / (1 + exp(-η)); (y - m) / sqrt(m * (1 - m) / (1 + d)))),
        (key = "nb1", fitter = fit_nb1_gllvm_grouped, yconv = Y -> Int.(Y),
         make = (β, Λ, d, g) -> G.NB1GroupedFit(β, Λ, d, g, G.LogLink(), NaN, true, 0),
         pearson = (y, η, d) -> (y - exp(η)) / sqrt(exp(η) * (1 + d))),
    )

    for c in cases
        @testset "$(c.key)" begin
            s = _GR1149[c.key]
            Y = c.yconv(mat(s["y"]))
            β = Float64.(s["beta"]); Λ = reshape(Float64.(s["lambda"]), p, 1)
            d = Float64.(s["phi"])
            ηR = mat(s["eta"]); lo = mat(s["cdf_lower"]); hi = mat(s["cdf_upper"])
            continuous = haskey(s, "residual")

            # 1. At gllvmTMB's estimates (no optimiser on the Julia side): the Laplace mode
            #    and the residual kernel alone. Measured agreement about 1e-9.
            fR = c.make(β, Λ, d, grp)
            @test predict(fR, Y; type = :link) ≈ ηR atol = 1e-7
            if continuous
                rR = mat(s["residual"])
                @test residuals(fR, Y) ≈ rR atol = 1e-7
                @test residuals(fR, Y; type = :dunnsmyth) == residuals(fR, Y)
                @test Φ.(residuals(fR, Y)) ≈ lo atol = 1e-8
            else
                zl = residuals(fR, Y; rng = _GR1149ConstRNG(0.0))
                zu = residuals(fR, Y; rng = _GR1149ConstRNG(prevfloat(1.0)))
                @test Φ.(zl) ≈ lo atol = 1e-8
                @test Φ.(zu) ≈ hi atol = 1e-8
                # a random draw lies inside gllvmTMB's interval, and a fixed rng reproduces
                z1 = residuals(fR, Y; rng = MersenneTwister(1))
                @test all(lo .- 1e-8 .<= Φ.(z1) .<= hi .+ 1e-8)
                @test z1 == residuals(fR, Y; rng = MersenneTwister(1))
                @test z1 != residuals(fR, Y; rng = MersenneTwister(2))
            end
            # Pearson from gllvmTMB's linear predictor and dispersion
            @test residuals(fR, Y; type = :pearson) ≈ c.pearson.(Y, ηR, d) atol = 1e-6

            # 2. End to end: Julia's own fit of the same data reaches gllvmTMB's optimum and
            #    gives the same residuals. Measured: logLik within 2e-8, residuals within 4e-5.
            fJ = c.fitter(Y; K = 1)
            @test fJ.converged
            @test fJ.loglik ≈ s["loglik"] atol = 1e-5
            @test G.StatsAPI.dof(fJ) == s["df"]
            if continuous
                @test residuals(fJ, Y) ≈ mat(s["residual"]) atol = 1e-3
            else
                @test Φ.(residuals(fJ, Y; rng = _GR1149ConstRNG(0.0))) ≈ lo atol = 1e-3
                @test Φ.(residuals(fJ, Y; rng = _GR1149ConstRNG(prevfloat(1.0)))) ≈ hi atol = 1e-3
            end

            # 3. Shared dispersions: species t reads its own group's value. A fit with two
            #    groups equals the one-group-per-species fit holding the expanded vector.
            g2 = [1, 1, 2, 2, 2]; d2 = [d[1], d[4]]
            f2 = c.make(β, Λ, d2, g2); f2x = c.make(β, Λ, d2[g2], grp)
            for type in (:dunnsmyth, :pearson)
                kw = continuous ? (; type) : (; type, rng = MersenneTwister(7))
                kwx = continuous ? (; type) : (; type, rng = MersenneTwister(7))
                @test residuals(f2, Y; kw...) == residuals(f2x, Y; kwx...)
            end
            @test residuals(f2, Y; type = :pearson) != residuals(fR, Y; type = :pearson)

            # 4. mask: an unobserved cell is NaN; with every cell of two species masked the
            #    other species' modes change, so compare with predict under the same mask.
            mask = trues(p, n); mask[2, 3] = false; mask[5, 10] = false; mask[1, n] = false
            rp = residuals(fR, Y; type = :pearson, mask = mask)
            @test isnan(rp[2, 3]) && isnan(rp[5, 10]) && isnan(rp[1, n])
            @test count(isnan, rp) == 3
            ηm = predict(fR, Y; type = :link, mask = mask)
            @test rp[mask] ≈ c.pearson.(Y, ηm, d)[mask] atol = 1e-10
            kwm = continuous ? (; mask) : (; mask, rng = MersenneTwister(3))
            rd = residuals(fR, Y; kwm...)
            @test isnan.(rd) == .!mask
            @test all(isfinite, rd[mask])

            # 5. arguments
            @test_throws ArgumentError residuals(fR, Y; type = :deviance)
            @test size(residuals(fR, Y)) == (p, n)
        end
    end

    @testset "offset fits: the fitted mean includes the training offset" begin
        s = _GR1149["gamma"]
        Y = mat(s["y"])
        O = repeat(log.(range(0.5, 2.0; length = n))', p, 1)
        fo = fit_gamma_gllvm_grouped(Y .* exp.(O); K = 1, offset = O)
        Yo = Y .* exp.(O)
        μ = predict(fo, Yo)
        α = fo.α[fo.group]
        @test residuals(fo, Yo; type = :pearson) ≈ (Yo .- μ) ./ sqrt.(μ .^ 2 ./ α)
        @test residuals(fo, Yo) == residuals(fo, Yo; offset = O)
        # new units from an offset fit need their own offset, as in predict
        @test_throws ArgumentError residuals(fo, Yo[:, 1:10])
    end
end
