using GLLVModels, Test, Random, LinearAlgebra, Distributions

# fit_coevolution_blockna and fit_coevolution_glm took malformed input a long way:
#   * blockna, d > T: BoundsError from the warm start;
#   * blockna, `missing` in a block: MethodError from `convert`; NaN: LinearAlgebra's unnamed
#     "matrix contains Infs or NaNs";
#   * blockna, a cross block K_HP too large for A_H and A_P (not one positive semidefinite
#     kernel): a fit with converged = true;
#   * glm, a singular or indefinite K_star: loglik = -Inf, converged = false, iterations = 0
#     and the random starting loadings, with no message.
# Each is now an ArgumentError that names the argument.

@testset "coevolution fitters refuse malformed input" begin
    rng = MersenneTwister(11)
    nH, nP = 8, 6
    function rcorr(n)
        X = randn(rng, n, 2n); S = X * X' / (2n); D = Diagonal(1 ./ sqrt.(diag(S)))
        return Matrix(Symmetric(D * S * D))
    end
    A_H = rcorr(nH); A_P = rcorr(nP); W = rand(rng, nH, nP)
    K = make_cross_kernel(A_H, A_P, W; rho = 0.5)
    K1 = make_cross_kernel(A_H, A_P, W; rho = 1.0)          # singular, still positive semidefinite
    TH, TP, d = 2, 2, 1; T = TH + TP; n = nH + nP
    Λ = reshape([0.9, 0.7, -0.6, 0.8], T, 1)
    Lk = cholesky(Symmetric(K)).L
    Yfull = (Λ * randn(rng, d, n) .+ 0.3 .* randn(rng, T, n)) * Lk'
    YHH = Yfull[1:TH, 1:nH]; YPP = Yfull[(TH + 1):end, (nH + 1):end]
    AHb, APb, KHP = K[1:nH, 1:nH], K[(nH + 1):end, (nH + 1):end], K[1:nH, (nH + 1):end]

    msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end

    @testset "fit_coevolution_blockna" begin
        ref = fit_coevolution_blockna(YHH, YPP, AHb, APb, KHP; d = 1)
        @test ref.converged && isfinite(ref.logLik)

        @test_throws ArgumentError fit_coevolution_blockna(YHH, YPP, AHb, APb, KHP; d = T + 1)
        @test occursin("d must be ≤ T", msg(() -> fit_coevolution_blockna(YHH, YPP, AHb, APb, KHP; d = T + 1)))
        # d = T is the largest admitted rank and still fits
        @test isfinite(fit_coevolution_blockna(YHH, YPP, AHb, APb, KHP; d = T).logLik)

        Ym = Matrix{Union{Missing,Float64}}(YHH); Ym[1, 2] = missing
        @test occursin("`missing` in `Y_HH`", msg(() -> fit_coevolution_blockna(Ym, YPP, AHb, APb, KHP; d = 1)))
        @test occursin("(1, 2)", msg(() -> fit_coevolution_blockna(Ym, YPP, AHb, APb, KHP; d = 1)))
        Yn = copy(YPP); Yn[2, 3] = NaN
        @test occursin("every cell of `Y_PP` must be a finite number", msg(() -> fit_coevolution_blockna(YHH, Yn, AHb, APb, KHP; d = 1)))
        Yi = copy(YHH); Yi[1, 1] = Inf
        @test occursin("every cell of `Y_HH` must be a finite number", msg(() -> fit_coevolution_blockna(Yi, YPP, AHb, APb, KHP; d = 1)))
        # a Union{Missing,Float64} matrix with nothing missing is the plain fit
        Yu = Matrix{Union{Missing,Float64}}(YHH)
        fu = fit_coevolution_blockna(Yu, YPP, AHb, APb, KHP; d = 1)
        @test fu.logLik ≈ ref.logLik rtol = 1e-8

        # cross block not compatible with the diagonal blocks (was: converged = true)
        @test occursin("not blocks of one species covariance",
                       msg(() -> fit_coevolution_blockna(YHH, YPP, AHb, APb, 3 .* KHP; d = 1)))
        # the check does not depend on the scale of the kernel
        @test occursin("not blocks of one species covariance",
                       msg(() -> fit_coevolution_blockna(YHH, YPP, 1e-10 .* AHb, 1e-10 .* APb, 3e-10 .* KHP; d = 1)))
        # diagonal blocks
        Aind = copy(AHb); Aind[1, 2] = Aind[2, 1] = 5.0
        @test occursin("not blocks of one species covariance",
                       msg(() -> fit_coevolution_blockna(YHH, YPP, Aind, APb, KHP; d = 1)))
        Aasym = copy(APb); Aasym[1, 2] += 0.3
        @test occursin("`A_P` must be symmetric",
                       msg(() -> fit_coevolution_blockna(YHH, YPP, AHb, Aasym, KHP; d = 1)))
        Knan = copy(KHP); Knan[1, 1] = NaN
        @test occursin("every entry of `K_HP` must be a finite number",
                       msg(() -> fit_coevolution_blockna(YHH, YPP, AHb, APb, Knan; d = 1)))

        # A joint kernel made with rho = 1 is singular. It still fits, and so does the same
        # kernel after rounding, which makes its smallest eigenvalue slightly negative.
        blocks(M) = (M[1:nH, 1:nH], M[(nH + 1):end, (nH + 1):end], M[1:nH, (nH + 1):end])
        f1 = fit_coevolution_blockna(YHH, YPP, blocks(K1)...; d = 1)
        @test isfinite(f1.logLik)
        neg = 0
        for digits in (6, 4)
            Kr = round.(Matrix(K1); digits)
            neg += eigmin(Symmetric(Kr)) < -1e-8 * eigmax(Symmetric(Kr))
            fr = fit_coevolution_blockna(YHH, YPP, blocks(Kr)...; d = 1)
            @test fr.converged
            @test fr.logLik ≈ f1.logLik atol = 0.05
        end
        @test neg >= 1          # at least one rounded kernel is not positive semidefinite
        # asymmetry of the size that a Float32 matrix inverse leaves
        Af = copy(AHb); Af[1, 2] += 3e-5
        @test fit_coevolution_blockna(YHH, YPP, Af, APb, KHP; d = 1).logLik ≈ ref.logLik atol = 0.05
    end

    @testset "fit_coevolution_glm" begin
        Z = Lk * randn(rng, n, d)
        Yc = [rand(rng, Poisson(exp(0.5 + dot(Λ[t, :], Z[j, :])))) for t in 1:T, j in 1:n]
        @test occursin("`K_star` must be positive definite",
                       msg(() -> fit_coevolution_glm(Yc, K - 2I; family = Poisson(), d = 1)))
        Kn = Matrix(K); Kn[1, 2] = Kn[2, 1] = NaN
        @test occursin("every entry of `K_star` must be a finite number",
                       msg(() -> fit_coevolution_glm(Yc, Kn; family = Poisson(), d = 1)))
        Ka = Matrix(K); Ka[1, 2] += 0.2
        @test occursin("`K_star` must be symmetric",
                       msg(() -> fit_coevolution_glm(Yc, Ka; family = Poisson(), d = 1)))
        # a kernel stored as one triangle is not symmetric either
        for tri in (UpperTriangular, LowerTriangular)
            @test occursin("`K_star` must be symmetric",
                           msg(() -> fit_coevolution_glm(Yc, Matrix(tri(Matrix(K))); family = Poisson(), d = 1)))
            @test occursin("`A_H` must be symmetric",
                           msg(() -> fit_coevolution_blockna(YHH, YPP, Matrix(tri(AHb)), APb, KHP; d = 1)))
        end
        # a valid kernel still fits
        Random.seed!(3)
        f = fit_coevolution_glm(Yc, K; family = Poisson(), d = 1)
        @test isfinite(f.loglik)
        # a kernel is refused only when the marginal likelihood is -Inf for it
        for M in (Matrix(K1), round.(Matrix(K1); digits = 4), round.(Matrix(K1); digits = 6))
            ll = GLLVModels.coevolution_glm_marginal_loglik(Poisson(), Yc, ones(T, n), fill(0.5, T), Λ, 1.0, M)
            refused = msg(() -> fit_coevolution_glm(Yc, M; family = Poisson(), d = 1, iterations = 2)) != ""
            @test refused == (ll == -Inf)
        end
    end
end
