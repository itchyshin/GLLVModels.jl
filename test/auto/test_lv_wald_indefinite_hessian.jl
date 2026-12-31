# `confint_lv_effects` (Wald): the delta-method covariance of B_lv = Λ·α' is J·inv(H)·Jᵀ, which
# is a covariance only when the observed information H is positive definite. The shared core
# `_lv_wald_from_hessian` inverted H with a bare `inv` and set `pd_hessian = true` whenever the
# inverse existed, so an INDEFINITE Hessian (a fit that stopped before reaching a maximum) was
# reported as positive definite, with finite standard errors and intervals read off a matrix
# that is not a covariance. `confint(fit, Y)` (`_family_wald`) already tests with a Cholesky.
using Test
using GLLVModels
using Random
using LinearAlgebra
using Distributions: NegativeBinomial

@testset "confint_lv_effects: an indefinite Hessian is not reported as positive definite" begin
    G = GLLVModels

    @testset "core: indefinite, negative definite, singular and PD Hessians" begin
        p, K, q = 3, 1, 1
        x = [0.1, 0.2, 0.3, 0.5, 1.0, 0.8, -0.6]          # [β(3); α(1); pack(Λ)(3)]
        ex = G._lv_effects_from_packed
        # negative curvature along beta[1] only: every B_lv variance in J inv(H) Jᵀ stays positive
        H1 = Matrix(Diagonal([-4.0, 4.0, 4.0, 2.0, 3.0, 3.0, 3.0]))
        # indefinite α / Λ[1] block (eigenvalues -2 and 4)
        H2 = Matrix(Diagonal([4.0, 4.0, 4.0, 1.0, 1.0, 3.0, 3.0])); H2[4, 5] = H2[5, 4] = 3.0
        H3 = -Matrix(Diagonal([4.0, 4.0, 4.0, 2.0, 3.0, 3.0, 3.0]))   # a minimum of the likelihood
        for H in (H1, H2, H3)
            @test !isposdef(Symmetric(H))
            r = G._lv_wald_from_hessian(H, x, p, K, q, 0.95, ex)
            @test r.pd_hessian == false                  # true on main
            @test all(isnan, r.se)                       # finite on main for H1 and H2
            @test all(isnan, r.lower) && all(isnan, r.upper)
            @test r.estimate == ex(x, p, K, q)           # the estimate does not depend on H
        end
        Hsing = Matrix(Diagonal([4.0, 4.0, 4.0, 0.0, 3.0, 3.0, 3.0]))
        rs = G._lv_wald_from_hessian(Hsing, x, p, K, q, 0.95, ex)
        @test rs.pd_hessian == false && all(isnan, rs.se)
        # a positive definite Hessian is unchanged: se² = diag(J inv(H) Jᵀ)
        A = [0.3 * sin(i * j) for i in 1:7, j in 1:7]; Hpd = A * A' + 2I
        rp = G._lv_wald_from_hessian(Hpd, x, p, K, q, 0.95, ex)
        J = G._fd_jacobian(t -> ex(t, p, K, q), x)
        @test rp.pd_hessian == true
        @test rp.se ≈ sqrt.(diag(J * inv(Symmetric(Hpd)) * J')) rtol = 1e-12
        @test all(rp.lower .< rp.estimate .< rp.upper)
    end

    @testset "NB2 X_lv fits stopped after one iteration" begin
        p, n, K = 5, 60, 2
        n_indef = 0
        for seed in 1:6
            rng = MersenneTwister(seed)
            X_lv = randn(rng, n, 1)
            lam = 0.4 .+ rand(rng, p, K); b = 0.5 .* randn(rng, p)
            Y = zeros(p, n)
            for s in 1:n
                z = 0.8 .* X_lv[s, 1] .+ randn(rng, K)
                for t in 1:p
                    Y[t, s] = rand(rng, NegativeBinomial(2.0, 2.0 / (2.0 + exp(b[t] + sum(lam[t, :] .* z)))))
                end
            end
            fit = fit_nb_gllvm(Y; K = K, X_lv = X_lv, iterations = 1)
            nll = G._lv_packed_nll(fit, Y, X_lv, 1, nothing, nothing)
            safenll = v -> (val = try nll(v) catch err; err isa InterruptException && rethrow(); 1e12 end; isfinite(val) ? val : 1e12)
            H = G._fd_hessian(safenll, collect(Float64, fit.theta_packed))
            ispd = all(isfinite, H) && isposdef(Symmetric((H .+ H') ./ 2))
            # The stopped fit gets no interval (refs #780). The flag is then set by hand, to
            # reach the positive-definiteness test at this point.
            @test_throws "did not converge" confint_lv_effects(fit, Y, X_lv)
            flagged = typeof(fit)((k === :converged ? true : getfield(fit, k)
                                   for k in fieldnames(typeof(fit)))...)
            r = confint_lv_effects(flagged, Y, X_lv)
            @test r.pd_hessian == ispd
            if !ispd
                n_indef += 1
                @test all(isnan, r.se) && all(isnan, r.lower) && all(isnan, r.upper)
            end
        end
        @test n_indef >= 1      # all six are indefinite on Julia 1.12.6 (min eigenvalue -11 to -118)
    end
end
