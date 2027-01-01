using GLLVModels, Test, Random, Distributions, TOML

# Issue #1149: residuals(fit, Y) was a MethodError for MixedFamilyFit, although predict and
# getLV exist. The reference is gllvmTMB's residuals(fit, type = "randomized_quantile") for
# a one-factor family = list(...) model with one trait of each family fit_mixed_gllvm
# supports (test/fixtures/gen_mixed_residuals_1149.R): the conditional linear predictor,
# the family CDF interval [cdf_lower, cdf_upper] of every cell and the normal-scale
# residual (deterministic for the gaussian, Gamma and Beta traits).

const _MX1149 = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "mixed_residuals_1149.toml"))

# An RNG whose rand() is a constant: v = 0 puts every Dunn-Smyth residual at the lower end
# F(y - 1) of its interval, v just below 1 at the upper end F(y).
struct _MX1149ConstRNG <: Random.AbstractRNG
    v::Float64
end
Random.rand(r::_MX1149ConstRNG, ::Random.SamplerTrivial{Random.CloseOpen01{Float64}}) = r.v

@testset "MixedFamilyFit residuals vs gllvmTMB (#1149)" begin
    G = GLLVModels
    p, n = _MX1149["p"], _MX1149["n"]
    mat(v) = reshape(Float64.(v), p, n)
    Φ(z) = cdf(Normal(), z)
    expit(η) = 1 / (1 + exp(-η))
    @test _MX1149["families"] == ["gaussian", "poisson", "binomial", "nbinom2", "Gamma", "Beta"]
    fams = [Normal(), Poisson(), Binomial(), NegativeBinomial(), Gamma(), Beta()]
    cont = [1, 5, 6]; disc = [2, 3, 4]
    Y = mat(_MX1149["y"])
    ηR = mat(_MX1149["eta"]); lo = mat(_MX1149["cdf_lower"]); hi = mat(_MX1149["cdf_upper"])
    rR = mat(_MX1149["residual"])
    d = Float64.(_MX1149["dispersion"]); d[[2, 3]] .= NaN        # Poisson, Binomial: none
    β = Float64.(_MX1149["beta"]); Λ = reshape(Float64.(_MX1149["lambda"]), p, 1)
    lower_rng = _MX1149ConstRNG(0.0); upper_rng = _MX1149ConstRNG(prevfloat(1.0))
    # Pearson residuals by hand from a linear predictor, the dispersions and trials
    function pearson(Y, η, d; Nb = 1)
        R = similar(η)
        for s in axes(η, 2)
            μ = η[1, s];             R[1, s] = (Y[1, s] - μ) / d[1]
            μ = exp(η[2, s]);        R[2, s] = (Y[2, s] - μ) / sqrt(μ)
            μ = expit(η[3, s]);      R[3, s] = (Y[3, s] - Nb * μ) / sqrt(Nb * μ * (1 - μ))
            μ = exp(η[4, s]);        R[4, s] = (Y[4, s] - μ) / sqrt(μ + μ^2 / d[4])
            μ = exp(η[5, s]);        R[5, s] = (Y[5, s] - μ) / sqrt(μ^2 / d[5])
            μ = expit(η[6, s]);      R[6, s] = (Y[6, s] - μ) / sqrt(μ * (1 - μ) / (1 + d[6]))
        end
        return R
    end

    # End to end first: it also supplies the bare family markers and links for the
    # hand-built fit below. Julia's own fit reaches gllvmTMB's optimum.
    # Measured: logLik within 1e-8, interval ends within 1e-5, residuals within 2e-5.
    fJ = fit_mixed_gllvm(Y; families = fams, K = 1)
    @testset "Julia fit of the same data" begin
        @test fJ.converged
        @test fJ.loglik ≈ _MX1149["loglik"] atol = 1e-5
        @test G.StatsAPI.dof(fJ) == _MX1149["df"]
        @test Φ.(residuals(fJ, Y; rng = lower_rng)) ≈ lo atol = 1e-3
        @test Φ.(residuals(fJ, Y; rng = upper_rng)) ≈ hi atol = 1e-3
        @test residuals(fJ, Y)[cont, :] ≈ rR[cont, :] atol = 1e-3
    end

    # At gllvmTMB's estimates (no optimiser on the Julia side): the Laplace mode and the
    # residual kernel alone. Measured agreement about 1e-10.
    fR = G.MixedFamilyFit(β, Λ, fJ.families, fJ.links, d, fJ.disp_index, fJ.n_disp, fJ.link,
                          NaN, true, 0)
    @testset "at gllvmTMB's estimates" begin
        @test predict(fR, Y; type = :link) ≈ ηR atol = 1e-7
        zl = residuals(fR, Y; rng = lower_rng); zu = residuals(fR, Y; rng = upper_rng)
        @test Φ.(zl) ≈ lo atol = 1e-8
        @test Φ.(zu) ≈ hi atol = 1e-8
        @test zl[cont, :] == zu[cont, :]                       # continuous traits: no draw
        @test zl[cont, :] ≈ rR[cont, :] atol = 1e-7
        @test all(zl[disc, :] .< zu[disc, :])
        z1 = residuals(fR, Y; rng = MersenneTwister(1))
        @test size(z1) == (p, n) && all(isfinite, z1)
        @test all(lo .- 1e-8 .<= Φ.(z1) .<= hi .+ 1e-8)
        @test z1 == residuals(fR, Y; rng = MersenneTwister(1))
        @test z1[disc, :] != residuals(fR, Y; rng = MersenneTwister(2))[disc, :]
        rp = residuals(fR, Y; type = :pearson)
        @test rp ≈ pearson(Y, ηR, d) atol = 1e-6
        @test rp[1, :] == z1[1, :]                             # Normal: both types (y - μ) / σ
        @test_throws ArgumentError residuals(fR, Y; type = :deviance)
    end

    @testset "binomial trait with trials" begin
        N = ones(Int, p, n); N[3, :] .= 5
        Yb = copy(Y); Yb[3, :] .= Float64.(mod.(1:n, 6))        # counts 0..5
        η = predict(fR, Yb; type = :link, N = N)
        @test residuals(fR, Yb; type = :pearson, N = N) ≈ pearson(Yb, η, d; Nb = 5) atol = 1e-10
        zl = residuals(fR, Yb; N = N, rng = lower_rng); zu = residuals(fR, Yb; N = N, rng = upper_rng)
        pr = expit.(η[3, :])
        @test Φ.(zl[3, :]) ≈ cdf.(Binomial.(5, pr), Yb[3, :] .- 1) atol = 1e-10
        @test Φ.(zu[3, :]) ≈ cdf.(Binomial.(5, pr), Yb[3, :]) atol = 1e-10
        Ybad = copy(Yb); Ybad[3, 1] = 6                         # more successes than trials
        @test_throws ArgumentError residuals(fR, Ybad; N = N)
    end

    @testset "a fit made with N uses its stored trial counts" begin
        N10 = fill(10, p, n)
        Yb = copy(Y); Yb[3, :] .= Float64.(mod.(1:n, 11))       # counts 0..10
        fN = fit_mixed_gllvm(Yb; families = fams, K = 1, N = N10)
        for type in (:pearson, :dunnsmyth)
            @test residuals(fN, Yb; type = type, rng = MersenneTwister(3)) ==
                  residuals(fN, Yb; type = type, rng = MersenneTwister(3), N = N10)
        end
        # all counts 0 or 1: one trial was assumed silently here, with no support error
        Y01 = copy(Y); Y01[3, :] .= Float64.(mod.(1:n, 2))
        η = predict(fN, Y01; type = :link)
        @test residuals(fN, Y01; type = :pearson) ≈ pearson(Y01, η, fN.dispersion; Nb = 10) atol = 1e-10
        # new sites need their own N, as in predict
        @test_throws ArgumentError residuals(fN, Yb[:, 1:10])
        @test size(residuals(fN, Yb[:, 1:10]; N = N10[:, 1:10])) == (p, 10)
    end

    @testset "missing cells are NaN" begin
        Ym = convert(Matrix{Union{Missing, Float64}}, Y)
        gone = [(2, 3), (5, 10), (1, n)]
        for (t, s) in gone
            Ym[t, s] = missing
        end
        obs = .!ismissing.(Ym)
        η = predict(fR, Ym; type = :link)
        rp = residuals(fR, Ym; type = :pearson)
        @test isnan.(rp) == .!obs
        @test rp[obs] ≈ pearson(Y, η, d)[obs] atol = 1e-10
        rd = residuals(fR, Ym; rng = MersenneTwister(4))
        @test isnan.(rd) == .!obs
        @test all(isfinite, rd[obs])
    end

    @testset "offset fits: the fitted mean includes the training offset" begin
        O = zeros(p, n); O[2, :] .= log.(range(0.5, 2.0; length = n))   # Poisson trait only
        fo = G.MixedFamilyFit(β, Λ, fJ.families, fJ.links, d, fJ.disp_index, fJ.n_disp,
                              fJ.link, NaN, true, 0, O)
        η = predict(fo, Y; type = :link)
        @test η != predict(fR, Y; type = :link)
        @test residuals(fo, Y; type = :pearson) ≈ pearson(Y, η, d) atol = 1e-10
        @test residuals(fo, Y; type = :pearson) == residuals(fo, Y; type = :pearson, offset = O)
        # new units from an offset fit need their own offset, as in predict
        @test_throws ArgumentError residuals(fo, Y[:, 1:10])
    end
end
