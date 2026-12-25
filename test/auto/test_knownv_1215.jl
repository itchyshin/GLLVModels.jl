using GLLVModels, Test, LinearAlgebra

# Known-V meta-analysis: when the heterogeneity variance sigma2 is at its lower boundary
# (below the 1e-8 ridge) its standard error is not meaningful. The numbers are kept
# (sigma2, SEs, return shape), converged = false, and one warning is printed.

const _KV = GLLVModels

@testset "known-V sigma2 at the zero boundary (dec-a-1215 knownv)" begin
    # three equal responses with V = 0: sigma2 collapses to its lower boundary
    y = fill(0.4, 3); X = ones(3, 1); V = zeros(3, 3)
    marker = meta_V(V)
    r = @test_logs (:warn, r"sigma2.*lower boundary") _KV._fit_gaussian_known_v(y, X, V, marker)
    @test r.converged == false
    @test r.sigma2 < 1e-8 && r.sigma2 > 0                  # returned unchanged, not set to 0
    @test isfinite(r.loglik)
    @test keys(r) == (:beta, :se_beta, :sigma2, :se_log_sigma, :se_sigma2, :loglik,
                      :converged, :marker_type)             # return shape unchanged

    # one study, V = 0.5
    r1 = @test_logs (:warn, r"sigma2.*lower boundary") _KV._fit_gaussian_known_v([0.3], ones(1, 1), fill(0.5, 1, 1), meta_V(fill(0.5, 1, 1)))
    @test r1.converged == false

    # genuine heterogeneity: no warning, converged as before
    y2 = [0.1, 0.9, -0.4, 1.3, 0.5, -0.2, 0.8, 1.1]; X2 = ones(8, 1)
    V2 = Diagonal(fill(0.05, 8)) |> Matrix
    r2 = @test_logs _KV._fit_gaussian_known_v(y2, X2, V2, meta_V(V2))
    @test r2.converged
    @test r2.sigma2 > 1e-3
end
