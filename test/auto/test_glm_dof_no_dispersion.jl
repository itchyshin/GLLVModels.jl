using GLLVModels, Test, Random
using Distributions: Poisson, Binomial, NegativeBinomial, Normal

# dof of a PhyloGLMFit / CoevolutionGLMFit is the length of the parameter vector the fitter
# optimises (loadings counted modulo rotation):
#   fit_phylo_glm:       [α; γ (q, with X); log σ²_phy; dispersion (Normal and NB2 only)]
#   fit_coevolution_glm: [β (T); vec(Λ) (T×d); dispersion (Normal and NB2 only)], σ²_phy held at 1
# A Poisson or binomial fit has no dispersion (`fit.dispersion` is NaN). dof counted one
# anyway, and for the coevolution fit also the σ²_phy that is not estimated.
@testset "dof(PhyloGLMFit, CoevolutionGLMFit) counts the estimated parameters only" begin
    @testset "fit_phylo_glm" begin
        Random.seed!(606)
        phy = GLLVModels.augmented_phy(
            "(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);")
        p = phy.n_leaves; n = 8
        Y = rand(0:6, p, n)
        Yb = rand(0:1, p, n)
        for (fam, y, ndisp) in ((Poisson(), Y, 0), (Binomial(), Yb, 0),
                                (NegativeBinomial(2.0, 0.5), Y, 1), (Normal(), float.(Y), 1))
            fit = fit_phylo_glm(y, phy; family = fam, iterations = 3)
            @test isnan(fit.dispersion) == (ndisp == 0)
            k = 2 + ndisp
            @test dof(fit) == k
            # aic and bic follow (the fit is not run to convergence: silence that warning)
            ll = fit.loglik
            @test (@test_logs min_level = Base.CoreLogging.Error aic(fit)) ≈ 2k - 2ll
            @test (@test_logs min_level = Base.CoreLogging.Error bic(fit, p * n)) ≈
                  k * log(p * n) - 2ll
        end
    end

    @testset "fit_coevolution_glm" begin
        Random.seed!(11)
        decay(m, c) = [exp(-c * abs(i - j)) for i in 1:m, j in 1:m]
        W = [exp(-abs(i - j) / 3) for i in 1:4, j in 1:3]
        K = Matrix(make_cross_kernel(decay(4, 0.4), decay(3, 0.4), W; rho = 0.5))
        n = size(K, 1); T = 4
        Y = rand(0:5, T, n)
        for d in (1, 2), (fam, ndisp) in ((Poisson(), 0), (NegativeBinomial(2.0, 0.5), 1))
            fit = fit_coevolution_glm(Y, K; family = fam, d = d, iterations = 3)
            @test fit.σ²_phy == 1.0                       # held, not estimated
            @test isnan(fit.dispersion) == (ndisp == 0)
            k = T + (T * d - div(d * (d - 1), 2)) + ndisp
            @test dof(fit) == k
            @test (@test_logs min_level = Base.CoreLogging.Error aic(fit)) ≈ 2k - 2 * fit.loglik
        end
    end
end
