# `_laplace_saturation_health` must assess the fitted linear predictor η = β + offset + Λz.
# It used to drop the offset (and the X_lv mean), so an offset fit reported max|η| and the
# saturated-cell counts of a different model and could miss saturation entirely.
using Test, GLLVModels, Random
const _G810 = GLLVModels

@testset "binomial saturation health uses the offset (f8-10-1214)" begin
    Random.seed!(1)
    p, n = 4, 60
    Λ = reshape([0.8, -0.6, 0.5, 0.7], p, 1); β = [0.2, -0.3, 0.1, 0.0]
    Z = randn(1, n)
    N = fill(8, p, n)
    draw(η) = [sum(rand() < 1 / (1 + exp(-η[t, i])) for _ in 1:N[t, i]) for t in 1:p, i in 1:n]

    @testset "direct: offset enters the mode and η" begin
        off = zeros(p, n); off[:, 1:30] .= 6.0
        Y = draw(β .+ off .+ Λ * Z)
        h = _G810._laplace_saturation_health(Y, N, Λ, β, _G810.LogitLink(), :fisher; offset = off)
        ref = 0.0
        for s in 1:n
            z = _G810._laplace_mode(_G810.Binomial(), view(Y, :, s), view(N, :, s), Λ, β,
                                    _G810.LogitLink(); offset = view(off, :, s))
            ref = max(ref, maximum(abs, β .+ off[:, s] .+ Λ * z))
        end
        @test h.max_abs_eta ≈ ref rtol = 1e-12
        @test h.max_abs_eta > 5.0
        # no offset ⇒ unchanged
        h0 = _G810._laplace_saturation_health(Y, N, Λ, β, _G810.LogitLink(), :fisher)
        @test h0 == _G810._laplace_saturation_health(Y, N, Λ, β, _G810.LogitLink(), :fisher; offset = nothing)
        @test_throws DimensionMismatch _G810._laplace_saturation_health(
            Y, N, Λ, β, _G810.LogitLink(), :fisher; offset = zeros(p, n - 1))
    end

    @testset "fit with a saturating offset reports the saturated cells" begin
        off = zeros(p, n); off[:, 1:30] .= 40.0          # η ≥ 30 on half the cells
        Y = draw(β .+ Λ * Z); Y[:, 1:30] .= N[:, 1:30]
        fit = @test_logs (:warn, r"saturation region") match_mode = :any _G810._fit_binomial_gllvm_laplace(
            Y; K = 1, N = N, offset = off)
        @test fit.saturation.n_clamp >= 120
        @test fit.saturation.max_abs_eta >= 30.0
    end

    @testset "X_lv fit: η includes the latent-score mean" begin
        X_lv = reshape(range(-2, 2; length = n), n, 1)
        alpha = reshape([3.0], 1, 1)
        Y = draw(β .+ Λ * (Z .+ (X_lv * alpha)'))
        fit = _G810._fit_binomial_gllvm_laplace(Y; K = 1, N = N, X_lv = X_lv)
        lv = _G810._lv_mean_eta(fit.Λ, Matrix{Float64}(X_lv), fit.alpha_lv)
        want = _G810._laplace_saturation_health(Y, N, fit.Λ, fit.β, fit.link, fit.hessian; offset = lv)
        @test fit.saturation.max_abs_eta == want.max_abs_eta
        bare = _G810._laplace_saturation_health(Y, N, fit.Λ, fit.β, fit.link, fit.hessian)
        @test fit.saturation.max_abs_eta != bare.max_abs_eta
    end
end
