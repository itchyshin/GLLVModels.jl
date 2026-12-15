using GLLVModels, Test, Random, Logging
import Distributions

# `getLV` on a grouped fit returned the generic search's last point for a unit whose mode
# search did not converge, with no message. A Gamma response of 1e30 at one cell gave a score
# of exactly 0.0 for that unit. It now warns once per call, naming the units; values are
# unchanged. Valid data give no warning.
@testset "getLV warns once per call for units whose mode search did not converge" begin
    rng = MersenneTwister(20261215)
    p, n = 4, 40
    Λ = reshape([0.8, -0.5, 0.4, 0.3], p, 1)
    β = [1.5, 0.5, 1.5, 0.2]
    η = β .+ Λ * randn(rng, n)'
    μ = exp.(η)
    Yg = [rand(rng, Distributions.Gamma(4.0, μ[t, i] / 4.0)) for t in 1:p, i in 1:n]
    Yc = [rand(rng, Distributions.NegativeBinomial(3.0, 3.0 / (3.0 + μ[t, i]))) for t in 1:p, i in 1:n]
    kw = (K = 1, group = [1, 1, 2, 2], iterations = 30)
    fit = fit_gamma_gllvm_grouped(Yg; kw...)
    fitnb = fit_nb_gllvm_grouped(Yc; kw...)

    # Clean data: no warning.
    Z0 = @test_logs min_level = Logging.Warn getLV(fit, Yg)
    @test all(isfinite, Z0)
    @test_logs min_level = Logging.Warn getLV(fitnb, Yc)

    # One extreme cell: exactly one warning naming the unit; other units unchanged.
    Yx = copy(Yg); Yx[2, 3] = 1e30
    Z1 = @test_logs (:warn, r"mode search did not converge for 1 of 40 units \(unit 3\)") getLV(fit, Yx)
    keep = setdiff(1:n, 3)
    @test Z1[keep, :] ≈ Z0[keep, :]

    # Two extreme units: still one warning for the call, naming both.
    Yy = copy(Yx); Yy[1, 7] = 1e30
    @test_logs (:warn, r"for 2 of 40 units \(unit 3, 7\)") getLV(fit, Yy)
end
