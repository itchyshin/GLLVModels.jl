using GLLVModels, Test, LinearAlgebra

# refs #2019. Known-V meta-analysis: when the data show no variation beyond V, sigma2 ends at its
# lower boundary, zero. The fit then reports converged = false, warns once, and gives NaN for the
# standard error of sigma2 (both scales). Every other number is kept.

const _KV = GLLVModels
_kv_fit(y, V; X = ones(length(y), 1)) = _KV._fit_gaussian_known_v(y, X, V, meta_V(V))

# The answer at sigma2 = 0 in closed form: generalised least squares with V + 1e-8 I.
function _kv_zero(y, V)
    W = inv(V + 1e-8 * I); X = ones(length(y), 1)
    b = (X' * W * X) \ (X' * W * y); e = y - X * b
    ll = -0.5 * (length(y) * log(2π) - logdet(W) + dot(e, W * e))
    return b[1], sqrt(inv(X' * W * X)[1]), ll
end

@testset "known-V: sigma2 at the zero boundary (refs #2019)" begin
    y3 = fill(0.4, 3); V3 = zeros(3, 3)                    # equal responses, V = 0
    y1 = [0.3]; V1 = fill(0.5, 1, 1)                       # one study
    # eight studies that agree more closely than their V allows
    y8 = [0.21, 0.35, 0.18, 0.40, 0.30, 0.26, 0.33, 0.24]
    V8 = Matrix(Diagonal([0.05, 0.08, 0.04, 0.10, 0.06, 0.07, 0.05, 0.09]))
    for (y, V) in ((y3, V3), (y1, V1), (y8, V8))
        r = @test_logs (:warn, r"sigma2.*lower boundary") _kv_fit(y, V)
        @test !r.converged
        @test isnan(r.se_log_sigma) && isnan(r.se_sigma2)
        @test 0 < r.sigma2 < 1e-8                          # as the search left it, not set to 0
        b, se, ll = _kv_zero(y, V)
        @test r.beta[1] ≈ b atol = 1e-6
        @test isapprox(r.se_beta[1], se; rtol = 1e-2)
        @test r.loglik ≈ ll atol = 1e-2
        @test keys(r) == (:beta, :se_beta, :sigma2, :se_log_sigma, :se_sigma2, :loglik,
                          :converged, :marker_type)        # return shape unchanged
    end

    # The same eight studies in units 1e3 and 1e4 times smaller (V 1e6 and 1e8 times larger).
    # There sigma2 stops above 1e-8 on the flat stretch, and is a zero all the same.
    @testset "effects multiplied by $k" for k in (1e3, 1e4)
        r = @test_logs (:warn, r"sigma2.*lower boundary") _kv_fit(k .* y8, k^2 .* V8)
        @test r.sigma2 > 1e-8
        @test !r.converged && isnan(r.se_log_sigma) && isnan(r.se_sigma2)
        b, se, _ = _kv_zero(y8, V8)
        @test r.beta[1] ≈ k * b rtol = 1e-6
        @test r.se_beta[1] ≈ k * se rtol = 1e-6
    end
end

@testset "known-V: sigma2 inside its range keeps its standard error" begin
    y2 = [0.1, 0.9, -0.4, 1.3, 0.5, -0.2, 0.8, 1.1]
    V2 = Matrix(Diagonal(fill(0.05, 8)))
    r2 = @test_logs _kv_fit(y2, V2)
    @test r2.converged
    # equal V: sigma2 = mean squared deviation - V, and the information is n / (2 (sigma2 + V)^2)
    s2 = sum(abs2, y2 .- sum(y2) / 8) / 8 - 0.05
    @test r2.sigma2 ≈ s2 atol = 1e-6
    @test r2.se_sigma2 ≈ (s2 + 0.05) * sqrt(2 / 8) rtol = 1e-4
    @test r2.se_log_sigma ≈ r2.se_sigma2 / (2 * r2.sigma2) rtol = 1e-8
end
