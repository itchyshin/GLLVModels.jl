using Test
using Random
using Distributions: Beta, Binomial, Gamma, Normal, Poisson, cdf, quantile
using GLLVModels

# Standalone verification of documented residual and PIT diagnostic behaviours
# across supported, restricted, and unsupported fit types (no slow model fits).
@testset "Residual and PIT diagnostics contract" begin
    G = GLLVModels

    @testset "direct PIT and Dunn-Smyth kernel helpers" begin
        # Continuous families reduce to exact deterministic PIT on the normal scale.
        @test G._ds_z_continuous(Normal(2.0, 0.5), 2.75) ≈ (2.75 - 2.0) / 0.5 atol = 1e-12

        d_beta = Beta(2.0, 3.0)
        @test cdf(Normal(), G._ds_z_continuous(d_beta, 0.4)) ≈ cdf(d_beta, 0.4) atol = 1e-12

        d_gamma = Gamma(3.0, 2.0)
        @test cdf(Normal(), G._ds_z_continuous(d_gamma, 5.0)) ≈ cdf(d_gamma, 5.0) atol = 1e-12

        # Discrete families randomize over [F(y - 1), F(y)] and stay finite in far tails.
        d_pois = Poisson(3.0)
        @test cdf(Normal(), G._ds_z_discrete(d_pois, 2, 0.0)) ≈ cdf(d_pois, 1) atol = 1e-12
        @test cdf(Normal(), G._ds_z_discrete(d_pois, 2, 1.0)) ≈ cdf(d_pois, 2) atol = 1e-12
        @test G._ds_z_discrete(d_pois, 2, 0.25) < G._ds_z_discrete(d_pois, 2, 0.75)

        d_bin = Binomial(5, 0.4)
        @test cdf(Normal(), G._ds_z_discrete(d_bin, 2, 0.5)) ≈
              0.5 * (cdf(d_bin, 1) + cdf(d_bin, 2)) atol = 1e-12

        z_tail = G._ds_z_discrete(Poisson(1.0), 40, 0.5)
        @test isfinite(z_tail)
        @test z_tail > quantile(Normal(), 1 - 1e-12)
    end

    @testset "supported Gaussian, Beta, Poisson, and Binomial residuals" begin
        p, n = 4, 4
        β = [0.2, -0.1, 0.3, 0.0]
        Λ = reshape([0.5, -0.3, 0.4, 0.2], p, 1)

        # Gaussian GllvmFit: :dunnsmyth equals :pearson and standardized (y - μ) / σ_eps.
        gfit = G.GllvmFit(
            G.GllvmModel(p, 1),
            (β = Float64[], σ_eps = 0.5, σ²_B = nothing, σ²_W = nothing,
             Λ = Λ, Λ_W = nothing, σ_phy = nothing, Λ_phy = nothing),
            -10.0, 1, true, nothing, 0.0,
        )
        Yg = [0.4 -0.3 0.8 0.1;
             -0.2  0.5 -0.4 0.2;
              0.6 -0.1  0.3 -0.5;
              0.1  0.2 -0.2  0.4]
        rg_ds = residuals(gfit, Yg)
        rg_p = residuals(gfit, Yg; type = :pearson)
        μg = predict(gfit, Yg)
        @test size(rg_ds) == (p, n)
        @test rg_ds == rg_p
        @test rg_ds ≈ (Yg .- μg) ./ gfit.pars.σ_eps atol = 1e-12
        @test_throws ArgumentError residuals(gfit, Yg; type = :deviance)

        # Continuous BetaFit: deterministic PIT matches Beta CDF; :pearson also works.
        φ = 6.0
        betafit = G.BetaFit(β, Λ, φ, G.LogitLink(), -10.0, true, 1)
        Ybeta = [0.2 0.5 0.7 0.3;
                 0.6 0.4 0.2 0.8;
                 0.3 0.7 0.5 0.4;
                 0.5 0.3 0.6 0.7]
        μbeta = predict(betafit, Ybeta)
        rbeta_ds = residuals(betafit, Ybeta)
        @test rbeta_ds == residuals(betafit, Ybeta; type = :dunnsmyth)
        @test cdf.(Normal(), rbeta_ds) ≈
              cdf.(Beta.(μbeta .* φ, (1 .- μbeta) .* φ), Ybeta) atol = 1e-10
        @test residuals(betafit, Ybeta; type = :pearson) ≈
              (Ybeta .- μbeta) ./ sqrt.(μbeta .* (1 .- μbeta) ./ (1 + φ)) atol = 1e-12

        # Discrete PoissonFit: seeded RNG reproducibility, CDF interval, and :pearson.
        pfit = G.PoissonFit(β, Λ, G.LogLink(), -10.0, true, 1, nothing, Float64[])
        Yp = [0 2 1 3;
              1 0 2 1;
              2 3 0 1;
              1 1 2 0]
        μp = predict(pfit, Yp)
        rp1 = residuals(pfit, Yp; rng = MersenneTwister(41))
        rp2 = residuals(pfit, Yp; rng = MersenneTwister(41))
        rp3 = residuals(pfit, Yp; rng = MersenneTwister(42))
        @test rp1 == rp2
        @test rp1 != rp3
        @test all(isfinite, rp1)
        @test all(cdf.(Poisson.(μp), Yp .- 1) .- 1e-12 .<= cdf.(Normal(), rp1) .<=
                  cdf.(Poisson.(μp), Yp) .+ 1e-12)
        @test residuals(pfit, Yp; type = :pearson) ≈ (Yp .- μp) ./ sqrt.(μp) atol = 1e-12
        @test_throws ArgumentError residuals(pfit, Yp; type = :deviance)

        # Discrete BinomialFit with multi-trial N: seeded RNG reproducibility and :pearson.
        bfit = G.BinomialFit(β, Λ, G.LogitLink(), -10.0, true, 1)
        Nmat = fill(4, p, n)
        Yb = [0 2 3 1;
              2 1 4 0;
              3 2 1 2;
              1 3 2 4]
        μb = predict(bfit, Yb; N = Nmat)
        rb1 = residuals(bfit, Yb; N = Nmat, rng = MersenneTwister(51))
        rb2 = residuals(bfit, Yb; N = Nmat, rng = MersenneTwister(51))
        rb3 = residuals(bfit, Yb; N = Nmat, rng = MersenneTwister(52))
        @test rb1 == rb2
        @test rb1 != rb3
        @test all(isfinite, rb1)
        @test all(cdf.(Binomial.(Nmat, μb), Yb .- 1) .- 1e-12 .<= cdf.(Normal(), rb1) .<=
                  cdf.(Binomial.(Nmat, μb), Yb) .+ 1e-12)
        @test residuals(bfit, Yb; N = Nmat, type = :pearson) ≈
              (Yb .- Nmat .* μb) ./ sqrt.(Nmat .* μb .* (1 .- μb)) atol = 1e-12
    end

    @testset "restricted and unsupported diagnostic cases" begin
        p, n = 4, 4
        β = [0.2, -0.1, 0.3, 0.0]
        Λ = reshape([0.5, -0.3, 0.4, 0.2], p, 1)

        # OrdinalFit: :dunnsmyth only; check_auto_residual flags ProbitLink only.
        ofit_logit = G.OrdinalFit(Λ, [-0.6, 0.6], 3, G.LogitLink(), -10.0, true, 1)
        ofit_probit = G.OrdinalFit(Λ, [-0.6, 0.6], 3, G.ProbitLink(), -10.0, true, 1)
        Yo = [1 2 3 2;
              2 1 2 3;
              3 2 1 2;
              1 3 2 1]
        ro1 = residuals(ofit_logit, Yo; rng = MersenneTwister(61))
        @test ro1 == residuals(ofit_logit, Yo; rng = MersenneTwister(61))
        @test ro1 != residuals(ofit_logit, Yo; rng = MersenneTwister(62))
        @test_throws ArgumentError residuals(ofit_logit, Yo; type = :pearson)
        @test check_auto_residual(ofit_logit).coherent === true
        @test check_auto_residual(ofit_logit).ordinal_probit === false
        chk_probit = check_auto_residual(ofit_probit)
        @test chk_probit.coherent === false
        @test chk_probit.ordinal_probit === true
        @test !isempty(chk_probit.messages)

        # OrderedBetaFit: :pearson only; :dunnsmyth raises ArgumentError.
        obfit = G.OrderedBetaFit(β, Λ, -1.0, 1.0, 5.0, -10.0, true, 1)
        Yob = [0.0 0.4 1.0 0.6;
               0.3 0.0 0.7 1.0;
               1.0 0.5 0.2 0.0;
               0.2 0.8 0.5 0.9]
        rob = residuals(obfit, Yob)
        @test size(rob) == (p, n)
        @test all(isfinite, rob)
        @test rob == residuals(obfit, Yob; type = :pearson)
        @test_throws ArgumentError residuals(obfit, Yob; type = :dunnsmyth)

        # StudentTFit: :dunnsmyth PIT is clamped to [1e-12, 1 - 1e-12].
        stfit = G.StudentTFit(zeros(2), zeros(2, 1), 100.0, 1.0, G.IdentityLink(), -10.0, true, 1)
        Yst = [0.0 50.0; -50.0 0.0]
        rst = residuals(stfit, Yst; type = :dunnsmyth)
        @test rst[1, 1] ≈ 0.0 atol = 1e-12
        @test rst[1, 2] ≈ quantile(Normal(), 1 - 1e-12) atol = 1e-12
        @test rst[2, 1] ≈ quantile(Normal(), 1e-12) atol = 1e-12

        # Unsupported fit types do not define a two-argument residuals(fit, Y) method.
        @test !hasmethod(residuals, Tuple{G.GaussianPerVarFit, Matrix{Float64}})
        @test !hasmethod(residuals, Tuple{G.GaussianREMLFit, Matrix{Float64}})
        @test !hasmethod(residuals, Tuple{G.COMPoissonFit, Matrix{Float64}})
        @test !hasmethod(residuals, Tuple{G.TwoLevelFit, Matrix{Float64}})
    end
end
