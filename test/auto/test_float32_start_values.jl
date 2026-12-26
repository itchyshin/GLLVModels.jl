using GLLVModels, Test, Random, Distributions

# Start values went through `float.(x)`, which keeps a Float32 array as Float32. For
# fitters whose parameter vector has no Float64 dispersion entry, the whole
# optimisation then ran in single precision: the reported log-likelihood was a
# Float32 value (about 7 digits) with converged = true, and the variational Poisson
# fitter ended in a raw MethodError. A Float32 start must give the fit of the same
# start values stored as Float64.
@testset "Float32 start values do not put the fit in single precision" begin
    Random.seed!(11)
    p, n, K = 5, 60, 1
    L0 = reshape([0.5, 0.0, -0.5, 0.5, 0.25], p, 1)
    b0 = [1.0, 0.5, 1.0, 1.5, 1.0]
    z = randn(n)
    eta = b0 .+ L0 * z'
    Yc = [rand(Poisson(exp(eta[t, s]))) for t in 1:p, s in 1:n]
    Yp = [rand(Gamma(2.0, exp(eta[t, s]) / 2.0)) for t in 1:p, s in 1:n]
    b32 = Float32.(b0 .+ 0.1); L32 = Float32.(L0 .+ 0.1)
    b64 = Float64.(b32);       L64 = Float64.(L32)

    fitters = [
        ("fit_exponential_gllvm",
         (b, L) -> fit_exponential_gllvm(Yp; K = K, β_init = b, Λ_init = L)),
        ("fit_truncated_poisson_gllvm",
         (b, L) -> fit_truncated_poisson_gllvm(Yc .+ 1; K = K, β_init = b, Λ_init = L)),
        ("fit_censored_poisson_gllvm",
         (b, L) -> fit_censored_poisson_gllvm(Yc; K = K, β_init = b, Λ_init = L)),
        ("fit_poisson_gllvm_va",
         (b, L) -> GLLVModels.fit_poisson_gllvm_va(Yc; K = K, β_init = b, Λ_init = L)),
        ("fit_exponential_gllvm_va",
         (b, L) -> GLLVModels.fit_exponential_gllvm_va(Yp; K = K, β_init = b, Λ_init = L)),
    ]
    for (name, f) in fitters
        @testset "$name" begin
            ref = f(b64, L64)
            @test ref.converged && isfinite(ref.loglik)
            got = try
                f(b32, L32)
            catch err
                err
            end
            @test !(got isa Exception)
            if !(got isa Exception)
                @test got.converged
                @test got.loglik == ref.loglik          # the same start, the same fit
                @test got.β == ref.β
                @test got.Λ == ref.Λ
                @test eltype(got.β) === Float64 && eltype(got.Λ) === Float64
            end
        end
    end
end
