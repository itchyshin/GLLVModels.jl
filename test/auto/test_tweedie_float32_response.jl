using GLLVModels, Test, Random, Distributions

# `tweedie_logpdf` converted its arguments with `float`, which leaves a Float32 (or
# BigFloat) as it is. The normalising-series helper accepts Float64 only, so a Float32
# response raised a MethodError; the fitters catch errors in the objective, and a
# Float32 response matrix therefore gave loglik = -Inf, converged = false, no error.
@testset "Tweedie: Float32 responses give the Float64 answer" begin
    @testset "tweedie_logpdf scalar argument types" begin
        ref = tweedie_logpdf(2.0, 3.0, 1.0, 1.5)
        @test isfinite(ref)
        for args in ((2.0f0, 3.0, 1.0, 1.5), (2.0f0, 3.0f0, 1.0f0, 1.5f0),
                     (big"2.0", 3.0, 1.0, 1.5), (2.0, big"3.0", big"1.0", 1.5),
                     (2, 3, 1, 1.5), (2 // 1, 3 // 1, 1 // 1, 3 // 2))
            got = try
                tweedie_logpdf(args...)
            catch err
                err
            end
            @test got isa Float64
            got isa Float64 && @test got ≈ ref rtol = 1e-14
        end
        # the point mass at zero takes the same route
        @test tweedie_logpdf(0.0f0, 3.0f0, 1.0f0, 1.5f0) ≈ tweedie_logpdf(0.0, 3.0, 1.0, 1.5) rtol = 1e-14
    end

    # Compound Poisson-Gamma draws (power 1.5, φ = 1), rounded so that the Float32 and
    # Float64 matrices hold exactly the same values.
    Random.seed!(21)
    p, n, K = 4, 60, 1
    L = reshape([0.4, -0.3, 0.5, 0.2], p, 1)
    z = randn(n)
    function rtw(μ; φ = 1.0, pw = 1.5)
        λ = μ^(2 - pw) / (φ * (2 - pw)); a = (2 - pw) / (pw - 1); γ = φ * (pw - 1) * μ^(pw - 1)
        N = rand(Poisson(λ))
        return N == 0 ? 0.0 : rand(Gamma(N * a, γ))
    end
    Y = [round(rtw(exp(0.8 + L[t] * z[s])); digits = 3) for t in 1:p, s in 1:n]
    Y32 = Float32.(Y)
    Y64 = Float64.(Y32)
    @test any(==(0), Y64) && any(>(0), Y64)

    @testset "tweedie_marginal_loglik_laplace" begin
        ref = tweedie_marginal_loglik_laplace(Y64, L, fill(0.8, p), 1.0, 1.5)
        got = try
            tweedie_marginal_loglik_laplace(Y32, L, fill(0.8, p), 1.0, 1.5)
        catch err
            err
        end
        @test isfinite(ref)
        @test got isa Float64
        got isa Float64 && @test got ≈ ref rtol = 1e-12
    end

    @testset "fit_tweedie_gllvm" begin
        f64 = fit_tweedie_gllvm(Y64; K = K)
        f32 = fit_tweedie_gllvm(Y32; K = K)
        @test f64.converged && isfinite(f64.loglik)
        @test f32.converged
        @test f32.loglik ≈ f64.loglik rtol = 1e-8
    end

    @testset "fit_tweedie_gllvm_grouped" begin
        f64 = fit_tweedie_gllvm_grouped(Y64; K = K)
        f32 = fit_tweedie_gllvm_grouped(Y32; K = K)
        @test f64.converged && isfinite(f64.loglik)
        @test f32.converged
        @test f32.loglik ≈ f64.loglik rtol = 1e-8
    end
end
