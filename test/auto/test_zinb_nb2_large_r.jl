# G22-F1: the ZINB NB2 kernel must stay on the Poisson / ZIP limit at large
# dispersion. Forming p = r/(r+μ) rounds to 1 once μ is below an ulp of r
# (r = 2^54 and r = 1e16 with μ = 1), so the count distribution collapses to
# a point mass at zero: log P0 = 0 and log P(y>0) = -Inf.
using GLLVModels, Test, ForwardDiff, Distributions, SpecialFunctions

const _G22 = GLLVModels

_g22_pois(y, μ) = y * log(μ) - μ - loggamma(float(y) + 1)

@testset "G22-F1 ZINB NB2 kernel at large dispersion r" begin
    @testset "r = $(r) converges to the ZIP / Poisson limit (μ = 1)" for r in (2.0^54, 1.0e16)
        ηc = 0.0
        μ = exp(ηc)
        @test μ == 1.0
        for ηz in (-40.0, 0.4), y in (0, 1, 3, 7)
            π = inv(1 + exp(-ηz))
            pcs = _G22._tp_pieces(_G22.ZINB(r), y, ηz, ηc)
            zip = _G22._tp_pieces(_G22.ZIPoisson(), y, ηz, ηc)
            @test isfinite(pcs[5])
            @test pcs[5] ≈ zip[5] atol = 1e-10
            @test pcs[2] ≈ zip[2] atol = 1e-10
            @test pcs[4] ≈ zip[4] atol = 1e-8
            wc = _G22._tp_observed_Wc_z(_G22.ZINB(r), y, ηz, ηc, NaN)
            wc_zip = _G22._tp_observed_Wc_z(_G22.ZIPoisson(), y, ηz, ηc, NaN)
            @test wc ≈ wc_zip atol = 1e-8
            if y == 0
                @test pcs[5] ≈ log(π + (1 - π) * exp(-μ)) atol = 1e-12
                # The rounded kernel returns log(1) = 0, a point mass at zero.
                @test pcs[5] < -0.1
            else
                @test pcs[5] ≈ log1p(-π) + _g22_pois(y, μ) atol = 1e-12
            end
            if ηz == 0.4 && (y == 0 || y == 3)
                dη = ForwardDiff.derivative(
                    e -> _G22._tp_pieces(_G22.ZINB(r), y, ηz, e)[5], ηc)
                @test pcs[2] ≈ dη atol = 1e-8 rtol = 1e-8
            end
        end

        # Λ = 0 marginal is the independent ZINB loglik and must match ZIP.
        Y = [0 3; 1 0]
        βz = [0.4, -0.3]
        βc = [0.0, 0.0]
        Λ = zeros(2, 1)
        ll = _G22.zinb_marginal_loglik_laplace(Y, Λ, βz, βc, r)
        ll_zip = _G22.zip_marginal_loglik_laplace(Y, Λ, βz, βc)
        @test isfinite(ll)
        @test ll ≈ ll_zip atol = 1e-8
    end

    @testset "the approach to the ZIP limit does not snap to a point mass" begin
        ηz, ηc = 0.4, 0.0
        zip0 = _G22._tp_pieces(_G22.ZIPoisson(), 0, ηz, ηc)[5]
        zip3 = _G22._tp_pieces(_G22.ZIPoisson(), 3, ηz, ηc)[5]
        err0 = Float64[]
        err3 = Float64[]
        for r in (1.0e2, 1.0e4, 1.0e8, 1.0e12, 1.0e16, 2.0^54)
            logf0 = _G22._tp_pieces(_G22.ZINB(r), 0, ηz, ηc)[5]
            logf3 = _G22._tp_pieces(_G22.ZINB(r), 3, ηz, ηc)[5]
            @test isfinite(logf0) && isfinite(logf3)
            @test logf0 < -1e-3
            push!(err0, abs(logf0 - zip0))
            push!(err3, abs(logf3 - zip3))
        end
        # Each larger r is at least as close to the ZIP limit as the previous one.
        @test all(diff(err0) .<= 1e-9)
        @test all(diff(err3) .<= 1e-9)
        @test err0[end] < 1e-10
        @test err3[end] < 1e-10
    end

    @testset "moderate r matches the NB2 pmf, ForwardDiff, and a central difference" begin
        for r in (0.7, 2.0, 4.0, 20.0), ηc in (-0.5, 0.3, 1.2), ηz in (-1.0, 0.4), y in (0, 1, 5, 12)
            μ = exp(ηc)
            π = inv(1 + exp(-ηz))
            pcs = _G22._tp_pieces(_G22.ZINB(r), y, ηz, ηc)
            p0 = exp(-r * log1p(μ / r))
            ref = y == 0 ? log(π + (1 - π) * p0) :
                           log1p(-π) + logpdf(NegativeBinomial(r, r / (r + μ)), y)
            @test pcs[5] ≈ ref atol = 1e-10 rtol = 1e-10
            d = ForwardDiff.derivative(e -> _G22._tp_pieces(_G22.ZINB(r), y, ηz, e)[5], ηc)
            @test pcs[2] ≈ d atol = 1e-9 rtol = 1e-9
            h = 1e-6
            fd = (_G22._tp_pieces(_G22.ZINB(r), y, ηz, ηc + h)[5] -
                  _G22._tp_pieces(_G22.ZINB(r), y, ηz, ηc - h)[5]) / (2h)
            @test pcs[2] ≈ fd atol = 1e-6 rtol = 1e-6
        end
    end
end
