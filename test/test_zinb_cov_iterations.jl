# #781: fit_zinb_gllvm_cov(iterations = 0) must not report converged = true,
# and θ_init must be rejected when it is non-finite. On origin/main
# e6cfcd4ee the zero-iteration path hard-coded converged=true, including
# for a NaN start that produced the 1e12 sentinel loglik.

using GLLVModels, Test, Random, Distributions

@testset "fit_zinb_gllvm_cov iterations <= 0 (#781)" begin
    Random.seed!(11)
    Y = Float64.(rand(Poisson(2), 4, 60))
    X = randn(4, 60, 1)

    @testset "zero iterations is not a converged fit" begin
        f = fit_zinb_gllvm_cov(Y; X = X, K = 1, iterations = 0)
        @test f isa ZINBCovFit
        @test !f.converged
        @test f.iterations == 0
        @test isfinite(f.loglik)
    end

    @testset "absurd finite start is still not converged" begin
        θ = vcat(fill(30.0, 4), 0.0, fill(30.0, 4), 0.0, zeros(4), 0.0)
        f = fit_zinb_gllvm_cov(Y; X = X, K = 1, iterations = 0, θ_init = θ)
        @test !f.converged
        @test f.iterations == 0
        @test isfinite(f.loglik)
    end

    @testset "non-finite θ_init is rejected" begin
        θ = vcat(fill(NaN, 4), 0.0, fill(30.0, 4), 0.0, zeros(4), 0.0)
        err = try
            fit_zinb_gllvm_cov(Y; X = X, K = 1, iterations = 0, θ_init = θ)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("θ_init", msg)
        @test occursin("non-finite", msg)
    end
end

# Covariate ZIP / ZINB fits stalled at the Laplace breakdown guard (2026-12-14).
# `fit_zip_gllvm` (#739) and `fit_zinb_gllvm` (#932) report an optimum whose smallest site
# precision eigenvalue is within 10% of `ZI_LAPLACE_EIGMIN_FLOOR` as `converged = false`:
# a line search into the 1e12 sentinel is a zero step, which Optim calls converged. The
# covariate fitters did not make the check. On the fixed data below (5 traits, 50 sites,
# one covariate) `fit_zip_gllvm_cov` returned `converged = true` with that eigenvalue at
# exactly 0.1, the floor; so did 24 of 40 simulated draws of the same design.
using LinearAlgebra

@testset "fit_zip_gllvm_cov / fit_zinb_gllvm_cov: an optimum at the guard is not converged" begin
    Y = [
        5 2 2 3 3 1 3 4 0 0 2 3 3 1 1 0 1 0 6 2 0 0 4 0 1 6 0 0 4 0 0 4 4 0 0 4 0 4 3 3 3 0 2 3 6 0 0 0 1 0
        0 1 1 1 3 3 5 4 8 3 0 2 5 4 0 3 0 0 1 5 0 0 1 2 4 3 1 4 0 3 7 0 0 1 5 0 2 0 5 3 1 5 1 3 7 7 3 8 2 2
        12 1 0 8 0 0 2 0 0 0 11 0 3 4 3 11 0 28 17 0 5 0 0 3 0 2 9 6 6 0 0 0 1 4 0 6 7 8 4 0 2 9 0 6 0 1 2 2 3 0
        0 6 22 0 26 48 14 5 1 48 0 1 0 2 11 0 0 0 0 0 0 0 0 0 0 2 0 0 0 0 31 20 62 1 3 0 0 0 11 0 0 1 9 0 67 0 4 32 17 1
        0 5 5 0 11 9 0 9 2 12 0 0 0 1 7 3 1 0 0 8 1 2 0 0 10 6 0 1 0 4 9 11 0 0 3 0 1 0 6 3 0 0 9 2 19 9 3 6 7 3
    ]
    x = [0.113, 0.832, -1.825, -0.272, -0.192, -1.562, 1.779, 0.236, 0.77, -0.156, -0.545, -1.185,
         0.234, -0.175, -1.069, 0.946, -0.41, -0.318, 1.458, 0.213, -1.436, 1.434, -1.033, -1.712,
         0.041, 0.963, 1.841, 0.723, -1.398, -0.799, -0.62, 1.547, -0.201, 0.227, -0.68, 0.597,
         -0.314, -0.063, 0.957, -0.161, -2.163, 1.06, -0.321, -0.517, 1.883, -0.543, 0.95, -0.35,
         0.753, 0.174]
    p, n = size(Y)
    X = reshape(repeat(permutedims(x), p, 1), p, n, 1)
    GM = GLLVModels
    floor_ = GM.ZI_LAPLACE_EIGMIN_FLOOR

    # Smallest site precision eigenvalue I + Λc'(W_obs .* Λc) at a covariate fit, written
    # out here (not through the package helper) so the test does not lean on the fix.
    function min_site_eigen(fam, f)
        Oz = GM._build_offset(X, f.γz); Oc = GM._build_offset(X, f.γc)
        Λz = zeros(p, size(f.Λc, 2)); m = Inf
        for s in 1:n
            y = view(Y, :, s)
            ẑ, ok = GM._twopart_mode_search(fam, y, Λz, f.Λc, f.βz, f.βc;
                                            offsetz = view(Oz, :, s), offsetc = view(Oc, :, s))
            ok || return -Inf
            ηz = f.βz .+ Oz[:, s]; ηc = f.βc .+ Oc[:, s] .+ f.Λc * ẑ
            W = [GM._tp_observed_Wc_z(fam, y[t], ηz[t], ηc[t], NaN) for t in 1:p]
            m = min(m, eigmin(Symmetric(f.Λc' * (W .* f.Λc) + I)))
        end
        return m
    end

    fz = fit_zip_gllvm_cov(Y; X = X, K = 1)
    mz = min_site_eigen(GM.ZIPoisson(), fz)
    @test !(fz.converged && mz < 1.1 * floor_)
    # This data does stall at the guard, so the fit must be flagged, with the warning.
    @test mz < 1.1 * floor_
    @test !fz.converged
    @test_logs (:warn, r"fit_zip_gllvm_cov: the optimum sits at the Laplace breakdown guard") match_mode = :any fit_zip_gllvm_cov(Y; X = X, K = 1)

    fn = fit_zinb_gllvm_cov(Y; X = X, K = 1)
    mn = min_site_eigen(GM.ZINB(fn.r), fn)
    @test !(fn.converged && mn < 1.1 * floor_)

    # `:fisher` has no guard, so its verdict is untouched by the check.
    ff = fit_zip_gllvm_cov(Y; X = X, K = 1, hessian = :fisher)
    @test ff.converged
    @test isfinite(ff.loglik)
end
