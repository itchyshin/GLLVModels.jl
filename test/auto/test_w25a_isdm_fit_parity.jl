module TestW25AIsdmFitParity

using Test
using Random
using Distributions: Poisson, Binomial
using GLLVModels

@testset "iSDM fit controls, starts and extractors" begin
    rng = Random.Xoshiro(2501)
    family = isdm_sources(counts = Poisson(), survey = (Binomial(), CLogLogLink()))
    data = (cell_id = repeat(string.(1:8), inner = 4),
            trait = repeat(["a", "a", "b", "b"], 8),
            isdm_source = repeat(["counts", "survey"], 16),
            env = repeat(randn(rng, 8), inner = 4),
            value = repeat([1., 0., 2., 1., 3., 1., 1., 0.], 4))
    glm = :(value ~ 0 + trait + env)
    latent_form = :(value ~ 0 + trait + env + latent(0 + trait | cell_id, d = 1))
    tab = isdm_table(glm, data; family = family)
    unique_tab = isdm_table(latent_form, data; family = family)
    @test size(tab.X) == (32, 3)
    @test unique_tab.unique

    @testset "controls on both entry points" begin
        for fit in ((; kw...) -> fit_isdm_gllvm(tab; kw...),
                    (; kw...) -> fit_isdm_gllvm(glm, data; family = family, kw...))
            for k in (-1, 3, 1.0, true, missing, typemax(UInt))
                @test_throws ArgumentError fit(K = k)
            end
            for g in (:auto, "analytic", missing, nothing)
                @test_throws ArgumentError fit(gradient = g)
            end
            for n in (-1, false, 1.5, Inf, nothing, typemax(UInt))
                @test_throws ArgumentError fit(iterations = n)
                @test_throws ArgumentError fit(newton_maxiter = n)
            end
            for t in (Inf, true, missing, "1e-6")
                @test_throws ArgumentError fit(g_tol = t)
            end
        end
        @test_throws ArgumentError fit_isdm_gllvm(unique_tab; K = 0)
        @test_throws ArgumentError fit_isdm_gllvm(
            :(value ~ 0 + trait + env + latent(0 + trait | cell_id, d = 3)),
            data; family = family)
    end

    @testset "start shapes and values" begin
        for b in (zeros(2), zeros(4), zeros(1, 3))
            @test_throws DimensionMismatch fit_isdm_gllvm(tab; b_init = b)
        end
        for L in (zeros(2), zeros(1, 2), zeros(3, 1), zeros(2, 2))
            @test_throws DimensionMismatch fit_isdm_gllvm(unique_tab; Λ_init = L)
        end
        @test_throws DimensionMismatch fit_isdm_gllvm(unique_tab; Lambda_init = zeros(1, 2))
        for d in (zeros(1), zeros(3), zeros(1, 2))
            @test_throws DimensionMismatch fit_isdm_gllvm(unique_tab; log_diag_init = d)
        end
        for x in (Inf, -Inf, NaN, missing, "bad")
            @test_throws ArgumentError fit_isdm_gllvm(tab; b_init = Any[0, x, 0])
            @test_throws ArgumentError fit_isdm_gllvm(unique_tab; Lambda_init = reshape(Any[x, 0], 2, 1))
            @test_throws ArgumentError fit_isdm_gllvm(unique_tab; theta_diag_B_init = Any[0, x])
        end
        @test_throws ArgumentError fit_isdm_gllvm(glm, data; family = family, b_init = 0)
        # unused starts are ignored, and legitimate limit settings are accepted
        for kw in ((theta_diag_B_init = zeros(2),), (K = 0, Λ_init = zeros(2, 1)),
                   (K = 0, newton_maxiter = 0), (iterations = 0,), (g_tol = 0,),
                   (b_init = zeros(3, 1),), (newton_tol = 0,))
            @test fit_isdm_gllvm(tab; kw...) isa GLLVModels.IsdmFit
        end
        # starts that worked before the checks: tuples, Booleans (such as `Matrix(I, p, K)`)
        # and anything in the unread upper triangle of the loadings
        for kw in ((b_init = (0.0, 0.0, 0.0),), (b_init = falses(3),))
            @test fit_isdm_gllvm(tab; iterations = 1, kw...) isa GLLVModels.IsdmFit
        end
        for kw in ((Λ_init = Bool[1; 0;;],), (K = 2, Λ_init = [0.3 NaN; 0.1 0.2]),
                   (log_diag_init = (-1, -1),))
            @test fit_isdm_gllvm(unique_tab; iterations = 0, kw...) isa GLLVModels.IsdmFit
        end
        @test_throws ArgumentError fit_isdm_gllvm(unique_tab; Λ_init = zeros(2, 1),
                                                 Lambda_init = zeros(2, 1))
        @test_throws ArgumentError fit_isdm_gllvm(unique_tab; log_diag_init = zeros(2),
                                                 theta_diag_B_init = zeros(2))
    end

    @testset "likelihood rows and free parameters" begin
        f0 = fit_isdm_gllvm(glm, data; family = family, K = Int32(0), gradient = :finite,
                            b_init = zeros(Float32, 3), Λ_init = zeros(2, 0))
        @test f0.eta ≈ tab.X * coef(f0)
        # Short fits exercise the parameter layout without assuming convergence.
        f2 = fit_isdm_gllvm(tab; K = Int32(2), iterations = Int32(1),
                            newton_maxiter = Int16(100), newton_tol = 1f-8, g_tol = 1f-6,
                            Lambda_init = [0.3 0.0; 0.1 0.2])
        fu = fit_isdm_gllvm(unique_tab; iterations = 1, gradient = :analytic,
                            Λ_init = fill(0.2f0, 2, 1), log_diag_init = [-1, -1])
        @test size(f2.Λ) == (2, 2)
        @test length(fu.theta_diag_B) == 2
        # Three fixed terms, plus either three triangular loadings or
        # two loadings and two unique log SDs. Cell modes are integrated out.
        for (f, df) in ((f0, 3), (f2, 6), (fu, 7))
            @test isfinite(loglikelihood(f))
            @test loglikelihood(f) == f.loglik
            @test coef(f) == f.b_fix
            @test StatsAPI.coefnames(f) == tab.X_names
            @test StatsAPI.modelmatrix(f) == tab.X
            @test StatsAPI.response(f) == data.value
            @test nobs(f) == 32
            @test dof(f) == df
            @test StatsAPI.dof_residual(f) == 32 - df
            @test StatsAPI.deviance(f) == -2 * f.loglik
            @test aic(f) ≈ -2 * f.loglik + 2 * df
            @test bic(f) ≈ -2 * f.loglik + log(32) * df
        end
    end
end

end # module
