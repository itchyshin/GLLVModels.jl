using GLLVModels, Test, Random

# The Gaussian likelihood evaluators take their working type from
# promote_type(eltype(y), eltype(Λ), typeof(σ), ...). With integer data and integer
# parameter values that type was Int, and the first non-integer intermediate
# (1/σ², log 2π, a Cholesky factor) raised a raw InexactError. An all-integer call
# must return the value of the same call made with Float64 arguments.
@testset "Gaussian likelihood evaluators accept all-integer arguments" begin
    Random.seed!(3)
    p, n = 4, 6
    Yi = rand(-3:3, p, n)
    Li = reshape([1, 0, -1, 1], p, 1)
    grp = [1, 1, 2, 2, 3, 3]
    gidx = [[1, 2], [3, 4], [5, 6]]
    X3 = ones(Int, p, n, 1)
    Zi = reshape([1, 0, 1, 0, 1, 0], n, 1)
    Yf = Float64.(Yi); Lf = Float64.(Li); X3f = Float64.(X3); Zf = Float64.(Zi)

    pairs = [
        ("gaussian_marginal_loglik",
         () -> GLLVModels.gaussian_marginal_loglik(Yi, Li, 2),
         () -> GLLVModels.gaussian_marginal_loglik(Yf, Lf, 2.0)),
        ("gaussian_marginal_loglik, X and β",
         () -> GLLVModels.gaussian_marginal_loglik(Yi, Li, 2; X = X3, β = [1]),
         () -> GLLVModels.gaussian_marginal_loglik(Yf, Lf, 2.0; X = X3f, β = [1.0])),
        ("gaussian_marginal_loglik, σ²_B",
         () -> GLLVModels.gaussian_marginal_loglik(Yi, Li, 2; σ²_B = fill(1, p)),
         () -> GLLVModels.gaussian_marginal_loglik(Yf, Lf, 2.0; σ²_B = fill(1.0, p))),
        ("gaussian_reml_loglik",
         () -> gaussian_reml_loglik(Yi, X3, Li, 2),
         () -> gaussian_reml_loglik(Yf, X3f, Lf, 2.0)),
        ("gaussian_grouped_intercept_loglik",
         () -> gaussian_grouped_intercept_loglik(Yi, grp, Li, 2, 1),
         () -> gaussian_grouped_intercept_loglik(Yf, grp, Lf, 2.0, 1.0)),
        ("_grouped_slope_loglik",
         () -> GLLVModels._grouped_slope_loglik(Yi, gidx, Zi, Li, 2, reshape([1], 1, 1)),
         () -> GLLVModels._grouped_slope_loglik(Yf, gidx, Zf, Lf, 2.0, reshape([1.0], 1, 1))),
        ("gaussian_pervar_marginal_loglik",
         () -> gaussian_pervar_marginal_loglik(Yi, Li, fill(4, p)),
         () -> gaussian_pervar_marginal_loglik(Yf, Lf, fill(4.0, p))),
        ("gaussian_pervar_marginal_loglik, X and β",
         () -> gaussian_pervar_marginal_loglik(Yi, Li, fill(4, p); X = X3, β = [1]),
         () -> gaussian_pervar_marginal_loglik(Yf, Lf, fill(4.0, p); X = X3f, β = [1.0])),
    ]
    for (name, int_call, float_call) in pairs
        @testset "$name" begin
            ref = float_call()
            @test isfinite(ref)
            got = try
                int_call()
            catch err
                err
            end
            @test got isa Float64
            got isa Float64 && @test got ≈ ref rtol = 1e-12
        end
    end

    # Integer data with floating-point parameters (the ordinary call) is unchanged,
    # and a Float32 call still returns a Float32.
    @test GLLVModels.gaussian_marginal_loglik(Yi, Lf, 2.0) ≈
          GLLVModels.gaussian_marginal_loglik(Yf, Lf, 2.0) rtol = 1e-12
    @test GLLVModels.gaussian_marginal_loglik(Float32.(Yf), Float32.(Lf), 2f0) isa Float32
end
