# The 1e8 Gamma shape limit changes only the reported verdict (`converged`): bootstrap refits and
# `select_lv` treat such a fit as they did when it was reported as converged.
using Test, GLLVModels, TOML
using GLLVModels: Gamma

@testset "Gamma shape limit 1e8: bootstrap and select_lv" begin
    # Fixed near-deterministic values. `near(3e-5)` gives a shape near 2e9, `near(1.3e-4)`
    # one near 1.09e8.
    p, n = 4, 60
    β = [0.5, 1.0, 1.5, 0.8]
    λ = [0.5, -0.4, 0.3, 0.6]
    z = [sin(1.7s) for s in 1:n]
    noise(t, s) = sin(12.9898s + 78.233t)
    near(e) = [exp(β[t] + λ[t] * z[s]) * (1 + e * noise(t, s)) for t in 1:p, s in 1:n]

    @testset "shared-shape bootstrap, noise $e" for e in (3e-5, 1.3e-4)
        Y = near(e)
        fit = fit_gamma_gllvm(Y; K = 1)
        @test 1e8 <= fit.α < 1e12
        @test !fit.converged
        @test GLLVModels._family_ci(fit, Y).refit(Y).converged
        ci = confint(fit, Y; method = :bootstrap, n_boot = 12, seed = 1)
        @test ci.n_converged == 12
        i = findfirst(==("alpha"), ci.term)
        @test isfinite(ci.lower[i]) && isfinite(ci.upper[i])
    end

    @testset "bootstrap of latent-predictor effects" begin
        x = [cos(2.3s) for s in 1:n]
        X_lv = reshape(x, n, 1)
        Y = [exp(β[t] + λ[t] * (0.8x[s] + z[s])) * (1 + 3e-5 * noise(t, s)) for t in 1:p, s in 1:n]
        fit = fit_gamma_gllvm(Y; K = 1, X_lv = X_lv)
        @test 1e8 <= fit.α < 1e12
        @test !fit.converged
        ci = confint_lv_effects(fit, Y, X_lv; method = :bootstrap, n_boot = 12, seed = 1)
        # Nearly all: on some processors one of these near-deterministic refits stalls. If the
        # shape limit applied to the refits, none would count.
        @test ci.n_converged >= 10
        @test all(isfinite, ci.lower) && all(isfinite, ci.upper)
    end

    fixture = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "gamma_beta_upper_boundary.toml"))
    usair = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "usairpollution_gamma.toml"))
    Yu = reshape(Float64.(usair["Y_column_major"]), usair["p"], usair["n"])

    # These two already held: the grouped adapters switch both shape rules off for a refit.
    @testset "grouped bootstrap refits" begin
        fit = fit_gamma_gllvm_grouped(Yu; K = usair["K"])
        @test maximum(fit.α) >= 1e8 && !fit.converged
        @test GLLVModels._family_ci(fit, Yu).refit(Yu).converged

        c = fixture["gamma_huge_cov"]
        dims = (fixture["p"], fixture["n"])
        Yc = reshape(Float64.(c["Y_column_major"]), dims)
        Xc = reshape(Float64.(c["X_column_major"]), dims..., fixture["q"])
        fit = fit_gamma_gllvm_grouped_cov(Yc; X = Xc, K = fixture["K"], group = Int.(c["group"]))
        @test maximum(fit.α) >= 1e8 && !fit.converged
        @test GLLVModels._family_ci(fit, Yc; X = Xc).refit(Yc).converged
    end

    @testset "select_lv, shared shape" begin
        Y = near(3e-5)
        sel = select_lv(Y; family = Gamma(), Kmax = 2, pd_hessian = true)
        @test sel.best_k == 1
        @test !sel.best.converged
        i = findfirst(==(1), sel.K)
        @test !sel.converged[i]
        @test sel.pd_hessian[i] === true
        @test occursin("limit of the model", sel.attempts[1].message)
        strict = select_lv(Y; family = Gamma(), Kmax = 2, require_converged = true)
        @test strict.best_k == 1
    end

    @testset "select_lv, one shape per trait" begin
        sel = select_lv(Yu; family = Gamma(), disp_group = :species, Kmax = usair["K"],
                        pd_hessian = true)
        @test sel.best_k == 1
        @test maximum(sel.best.α) >= 1e8
        @test !sel.best.converged && !only(sel.converged)
        # Determined, not `missing`. Its sign is not tested: one trait is fitted almost exactly, so
        # the curvature in its shape is zero up to rounding and the sign depends on the processor.
        @test only(sel.pd_hessian) isa Bool
        @test occursin("limit of the model", sel.attempts[1].message)
    end
end
