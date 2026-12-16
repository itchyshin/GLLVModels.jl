# #753: em_fit_phylo must record the data-relative σ_eps² clamp and must not
# report converged = true on that floor. Rank-1 repro from the issue;
# on origin/main e6cfcd4ee this returns σ_eps = sqrt(eps()), converged=true
# after a handful of iterations. The floor is `1e-8 * mean(y.^2)`, so the
# same flags must hold after rescaling y. SQUAREM's main path (no fallback)
# must record the same clamp.

using GLLVModels, Test, Random

function _rank1_em_phylo_repro()
    Random.seed!(2)
    p, n = 5, 30
    Σ = [0.6^abs(i - j) for i in 1:p, j in 1:p]
    λ = [1.0, 0.8, -0.5, 0.3, 0.9]
    y = λ * randn(n)'
    return y, Σ
end

function _assert_sigma_eps_floor(fit, y)
    @test fit.sigma_eps_boundary
    @test !fit.converged
    @test isfinite(fit.logLik)
end

@testset "em_fit_phylo σ_eps floor (#753)" begin
    y, Σ = _rank1_em_phylo_repro()

    @testset "plain EM, unit scale" begin
        fit = em_fit_phylo(y, 1, Σ; max_iter = 3000, assert_monotone = false)
        _assert_sigma_eps_floor(fit, y)
    end

    @testset "plain EM flags invariant to rescaling y" begin
        flags = Tuple{Bool,Bool}[]
        for c in (1.0, 1e-5, 1e5)
            yc = c .* y
            fit = em_fit_phylo(yc, 1, Σ; max_iter = 3000, assert_monotone = false)
            _assert_sigma_eps_floor(fit, yc)
            push!(flags, (fit.converged, fit.sigma_eps_boundary))
        end
        @test flags[1] == flags[2] == flags[3]
        @test flags[1] == (false, true)
    end

    @testset "SQUAREM main path records the same floor" begin
        flags = Tuple{Bool,Bool}[]
        for c in (1.0, 1e-5, 1e5)
            yc = c .* y
            fit = em_fit_phylo_squarem(yc, 1, Σ; max_iter = 3000,
                                       assert_monotone = false,
                                       safety_check = false)
            @test !fit.fallback_used
            _assert_sigma_eps_floor(fit, yc)
            push!(flags, (fit.converged, fit.sigma_eps_boundary))
        end
        @test flags[1] == flags[2] == flags[3]
        @test flags[1] == (false, true)
    end
end

# The floor path must be reachable with the DEFAULT `assert_monotone = true`.
# A clamped M-step is not the Q-function maximiser, so the log-lik may drop; on
# main that drop raised "EM monotonicity violated" (rank-1 data, single-site
# data), and exactly rank-K_B data with K_B >= 2 failed earlier still with a raw
# PosDefException because the PPCA start for σ_eps sat at rounding level.
@testset "em_fit_phylo σ_eps floor with the default monotonicity check" begin
    y, Σ = _rank1_em_phylo_repro()

    @testset "rank-1 data, K_B = 1" begin
        fit = em_fit_phylo(y, 1, Σ; max_iter = 3000)
        _assert_sigma_eps_floor(fit, y)
    end

    @testset "single site (n = 1)" begin
        Random.seed!(5)
        y1 = randn(5, 1)
        fit = em_fit_phylo(y1, 1, Σ; max_iter = 200)
        _assert_sigma_eps_floor(fit, y1)
    end

    @testset "exactly rank-2 data, K_B = 2" begin
        Random.seed!(7)
        y2 = randn(5, 2) * randn(2, 12)
        fit = em_fit_phylo(y2, 2, Σ; max_iter = 200)
        _assert_sigma_eps_floor(fit, y2)
    end

    @testset "interior fits still assert monotonicity" begin
        # Full-rank data: no clamp, so the trace must stay monotone and the
        # check is still armed (it did not fire).
        Random.seed!(9)
        yi = randn(5, 40)
        fit = em_fit_phylo(yi, 1, Σ; max_iter = 200)
        @test !fit.sigma_eps_boundary
        @test all(diff(fit.loglik_trace) .>= -1e-7)
    end
end
