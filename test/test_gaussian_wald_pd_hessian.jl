# Gaussian Wald pd_hessian must be a real positive-definite test (#727).
# An indefinite Hessian can invert with an all-positive diagonal, so
# `diag(inv(H)) > 0` reports a saddle as positive definite. The family
# Wald path uses Cholesky; this file pins the same test on the Gaussian path.
using Test, LinearAlgebra
using GLLVModels
using Random, Distributions

@testset "Gaussian Wald indefinite Hessian is not PD" begin
    # Eigenvalues 1 and -100. diag(inv(H)) is positive, so the old check passes.
    Q = [1.0 1.0; 1.0 -1.0] / sqrt(2)
    H = Q * Diagonal([1.0, -100.0]) * Q'
    Hsym = Symmetric((H .+ H') ./ 2)
    Σ = inv(Hsym)
    @test all(diag(Σ) .> 0)
    @test !isposdef(Hsym)

    V, se, pd = GLLVModels._gaussian_wald_covariance_from_hessian(H, 2)
    @test pd == false
    @test all(isnan, se)
    @test all(isnan, V)

    # A positive-definite Hessian still reports finite SEs.
    Hpd = [2.0 0.3; 0.3 1.5]
    Vpd, sepd, pdpd = GLLVModels._gaussian_wald_covariance_from_hessian(Hpd, 2)
    @test pdpd
    @test isposdef(Symmetric(Hpd))
    @test sepd ≈ sqrt.(diag(inv(Symmetric(Hpd))))
    @test diag(Vpd) == sepd .^ 2
    @test issymmetric(Vpd)
end

# A Hessian that is singular to rounding can still pass the Cholesky. The
# Gaussian Wald path then either threw a raw `SingularException` from `inv`
# (out of `confint`, `vcov`, `stderror` and `coef_table`) or reported
# `pd_hessian = true` with standard errors near 1e7.
@testset "Gaussian Wald: a Hessian singular to working precision is not PD" begin
    f = GLLVModels._gaussian_wald_covariance_from_hessian

    # Determinant exactly 0, yet the Cholesky succeeds (sqrt(2) is inexact)
    # and the LU inside `inv` meets an exact zero pivot.
    H = [2.0 1.0; 1.0 0.5]
    @test H[1, 1] * H[2, 2] - H[1, 2] * H[2, 1] == 0.0
    @test issuccess(cholesky(Symmetric(H); check = false))
    @test_throws SingularException inv(Symmetric(H))
    V, se, pd = f(H, 2)
    @test pd == false
    @test all(isnan, se)
    @test all(isnan, V)

    # The same matrix inside a larger, otherwise well-conditioned Hessian.
    H3 = [3.0 0.0 0.0; 0.0 2.0 1.0; 0.0 1.0 0.5]
    V3, se3, pd3 = f(H3, 3)
    @test pd3 == false
    @test all(isnan, se3)
    @test all(isnan, V3)

    # Hessian of a one-trait, one-factor Gaussian fit (8 sites), order
    # (beta, log sigma_eps, Lambda): the lower 2 x 2 block is singular because
    # only Lambda^2 + sigma_eps^2 is identified. Whether `inv` throws on it
    # depends on rounding; it must never be reported positive definite.
    Hfit = [11.27954361447512 -1.8106105503790104e-9 -1.20185195129352e-9;
            -1.8106105503790104e-9 10.239999999999998 6.797132531067061;
            -1.20185195129352e-9 6.797132531067061 4.511817445790051]
    Vf, sef, pdf = f(Hfit, 3)
    @test pdf == false
    @test all(isnan, sef)
    @test all(isnan, Vf)

    # Ill-conditioned but invertible Hessians keep their Wald SEs: condition
    # number 1e12 is far above working precision.
    Hill = [1.0 0.0; 0.0 1e-12]
    Vi, sei, pdi = f(Hill, 2)
    @test pdi
    @test sei ≈ [1.0, 1e6]
    @test diag(Vi) == sei .^ 2

    # End to end: one trait, one factor. No call may throw, and a fit whose
    # Hessian is not positive definite carries no finite Wald SE.
    for (n, seeds) in ((8, 1:12), (40, 1:12))
        for seed in seeds
            rng = MersenneTwister(seed)
            Y = (0.5 .+ rand(rng, 1)) .* randn(rng, 1, n) .+ 0.3
            fit = fit_gllvm(Y; family = Normal(), K = 1)
            ci = confint(fit, Y)
            @test ci isa NamedTuple
            @test length(ci.se) == 3
            @test size(vcov(fit, Y)) == (3, 3)
            if !ci.pd_hessian
                @test all(isnan, ci.se)
            end
        end
    end
end
