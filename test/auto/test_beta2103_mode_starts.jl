# refs #2103: Beta missing-predictor sites can have two modes. The default search
# starts at the prior mean and can return the lower one. Extra starts now keep the
# higher log-posterior mode. Helpers and constants are prefixed so an unsharded
# Pkg.test() cannot collide with names from other files.
using GLLVModels, Test, LinearAlgebra, Distributions

const _BETA2103_Y = [0.013, 0.98]
const _BETA2103_N = ones(Int, 2)
const _BETA2103_BETA = [2.1, -1.8]
const _BETA2103_LAMBDA = ones(2, 1)
const _BETA2103_FAM = Beta(10.0, 1.0)
const _BETA2103_LINK = LogitLink()
const _BETA2103_BX = 0.5
const _BETA2103_MUX = 0.0
const _BETA2103_SX2 = 1.0
const _BETA2103_LOWER_MODE = [2.511578143867636, 1.255789071933818]
const _BETA2103_HIGHER_MODE = [-2.830633913700423, -1.4153169568502115]
const _BETA2103_LOWER_LAPLACE = -46.424835322227273
const _BETA2103_HIGHER_LAPLACE = -43.769314314809066
const _BETA2103_LOWER_LOGPOST = -45.535252968811605
const _BETA2103_HIGHER_LOGPOST = -42.85317102996754

function _BETA2103_logpost(z, x)
    η = GLLVModels._clamp_eta.(_BETA2103_BETA .+ _BETA2103_BX * x .+ _BETA2103_LAMBDA * z)
    μ, _, _, _ = GLLVModels._xs_glm(_BETA2103_FAM, _BETA2103_LINK, η, _BETA2103_N, _BETA2103_Y)
    return GLLVModels._xs_logker_sum(_BETA2103_FAM, μ, _BETA2103_N, _BETA2103_Y) -
           0.5 * dot(z, z) - 0.5 * (x - _BETA2103_MUX)^2 / _BETA2103_SX2
end

@testset "refs #2103 Beta missing-predictor multi-start finds the higher mode" begin
    z, x = GLLVModels._mode_xs(_BETA2103_FAM, _BETA2103_Y, _BETA2103_N, _BETA2103_LAMBDA,
                               _BETA2103_BETA, _BETA2103_LINK, _BETA2103_BX, _BETA2103_MUX,
                               _BETA2103_SX2)
    @test vcat(z, x) ≈ _BETA2103_HIGHER_MODE atol = 1e-7
    @test !(vcat(z, x) ≈ _BETA2103_LOWER_MODE)
    q = _BETA2103_logpost(z, x)
    @test q ≈ _BETA2103_HIGHER_LOGPOST atol = 1e-8
    @test q > _BETA2103_LOWER_LOGPOST + 1.0

    z_mi, x_mi = GLLVModels._mode_mi(_BETA2103_FAM, _BETA2103_Y, _BETA2103_N, _BETA2103_LAMBDA,
                                     _BETA2103_BETA, _BETA2103_LINK, [_BETA2103_BX], 0.0,
                                     [_BETA2103_MUX], ones(1, 1))
    @test vcat(z_mi, x_mi) ≈ _BETA2103_HIGHER_MODE atol = 1e-7

    v_xs = GLLVModels.laplace_loglik_site_xs(_BETA2103_FAM, _BETA2103_Y, _BETA2103_N,
        _BETA2103_LAMBDA, _BETA2103_BETA, _BETA2103_LINK;
        x_obs = nothing, b_x = _BETA2103_BX, μ_x = _BETA2103_MUX, σ_x2 = _BETA2103_SX2)
    v_mi = GLLVModels.laplace_loglik_site_mi(_BETA2103_FAM, _BETA2103_Y, _BETA2103_N,
        _BETA2103_LAMBDA, _BETA2103_BETA, _BETA2103_LINK;
        x = [missing], b = [_BETA2103_BX], μ = [_BETA2103_MUX], Lx = ones(1, 1))
    @test v_xs ≈ _BETA2103_HIGHER_LAPLACE atol = 1e-8
    @test v_mi ≈ _BETA2103_HIGHER_LAPLACE atol = 1e-8
    @test v_xs > _BETA2103_LOWER_LAPLACE + 1.0
end

@testset "refs #2103 ordinary Beta site keeps the single-start mode" begin
    yo = [0.62, 0.35, 0.48]
    no = ones(Int, 3)
    βo = [0.3, -0.4, 0.1]
    Λo = reshape([0.6, -0.3, 0.5], 3, 1)
    zo = zeros(1)
    xo = 0.0
    for _ in 1:100
        ηo = βo .+ 0.5 * xo .+ Λo * zo
        _, s, W, _ = GLLVModels._xs_glm(_BETA2103_FAM, _BETA2103_LINK, ηo, no, yo)
        c = 0.5 .* (Λo' * W)
        H = [Λo' * (W .* Λo) + I c; c' 0.5^2 * sum(W) + 1 / 1.0]
        Δ = GLLVModels._safe_solve(H, vcat(Λo' * s .- zo, 0.5 * sum(s) - (xo - 0.0) / 1.0))
        zo = zo .+ Δ[1:1]
        xo = xo + Δ[2]
        maximum(abs, Δ) < 1e-9 && break
    end
    z1, x1 = GLLVModels._mode_xs(_BETA2103_FAM, yo, no, Λo, βo, _BETA2103_LINK, 0.5, 0.0, 1.0)
    @test z1 == zo && x1 == xo
    @test GLLVModels.laplace_loglik_site_xs(_BETA2103_FAM, yo, no, Λo, βo, _BETA2103_LINK;
        x_obs = nothing, b_x = 0.5, μ_x = 0.0, σ_x2 = 1.0) ≈ 1.6808367775389733 atol = 1e-10
end

@testset "refs #2103 extra-start gate and Poisson path stay unchanged" begin
    @test GLLVModels._mi_beta_needs_starts(_BETA2103_Y, [1.0, 1.0], Matrix{Float64}(I, 2, 2))
    @test !GLLVModels._mi_beta_needs_starts([0.62, 0.35, 0.48], [1.0, 1.0, 1.0],
                                           Matrix{Float64}(I, 2, 2))
    yp = [2.0, 1.0, 3.0, 2.0, 4.0]
    np = ones(Int, 5)
    βp = [0.2, -0.1, 0.3, 0.0, 0.15]
    Λp = reshape([0.5, 0.4, -0.3, 0.35, 0.2], 5, 1)
    z, x = GLLVModels._mode_xs(Poisson(), yp, np, Λp, βp, LogLink(), 0.6, 0.4, 0.49)
    z2, x2 = GLLVModels._mode_mi(Poisson(), yp, np, Λp, βp, LogLink(), [0.6], 0.0, [0.4],
                                 fill(1 / 0.49, 1, 1))
    @test all(isfinite, z) && isfinite(x)
    @test vcat(z, x) ≈ vcat(z2, x2) atol = 1e-8
end
