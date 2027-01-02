# Issue #1177: Tweedie normalising series accuracy at small dispersion.
# At small φ, the Dunn–Smyth series width s0 = sqrt((p - 1) * j*) exceeds the fixed
# truncation cap; `_tweedie_logA`, `tweedie_logpdf`, `_tweedie_logA_ad`, and
# `_tweedie_rank_normalizer` now switch to a Stirling-factored 97-point trapezoidal
# quadrature on u ∈ [-12, 12] when s0 >= 100 (or j* >= 1e15).
using Test, GLLVModels
using ForwardDiff
using SpecialFunctions: besselix, loggamma

# Cancellation-free exact closed form for p = 1.5 (inverse Gaussian-mixed compound Poisson):
#   log f(y; μ, φ, 1.5) = -(2/φ)*(sqrt(μ) + y/sqrt(μ)) + 0.5*log(x) + 2*sqrt(x)
#                         + log(besselix(1, 2*sqrt(x))) - log(y),   x = 4*y/φ².
# Using 2*sqrt(x) = 4*sqrt(y)/φ, the O(1/φ) terms combine as -(2/φ)*(sqrt(μ) - sqrt(y))²/sqrt(μ).
function _tweedie_p15_exact_logpdf(y::Float64, μ::Float64, φ::Float64)
    x = 4.0 * y / φ^2
    z = 2.0 * sqrt(x)
    kern_plus_z = -(2.0 / φ) * (sqrt(μ) - sqrt(y))^2 / sqrt(μ)
    # Use the exact asymptotic form beyond AMOS's precision range (z = 5.7e20 at φ = 1e-20).
    log_ix = z > 1e5 ? (-0.5 * log(2π * z) - 3.0 / (8.0 * z)) : log(besselix(1, z))
    return kern_plus_z + 0.5 * log(x) + log_ix - log(y)
end

function _tweedie_p15_exact_logA(y::Float64, φ::Float64)
    x = 4.0 * y / φ^2
    z = 2.0 * sqrt(x)
    log_ix = z > 1e5 ? (-0.5 * log(2π * z) - 3.0 / (8.0 * z)) : log(besselix(1, z))
    return 0.5 * log(x) + z + log_ix - log(y)
end

# Independent high-term-count direct sum (for checking continuity right at the threshold).
function _tweedie_direct_logpdf(y::Float64, μ::Float64, φ::Float64, p::Float64)
    α = (2.0 - p) / (1.0 - p)
    nα = -α
    a = -α * log(y) + α * log(p - 1.0) - (1.0 - α) * log(φ) - log(2.0 - p)
    logW(j) = j * a - loggamma(j + 1.0) - loggamma(j * nα)
    j0 = max(1, round(Int, y^(2.0 - p) / (φ * (2.0 - p))))
    w0 = logW(float(j0))
    while true
        wu = logW(float(j0 + 1))
        if wu > w0
            j0 += 1; w0 = wu
        elseif j0 > 1
            wd = logW(float(j0 - 1))
            if wd > w0
                j0 -= 1; w0 = wd
            else
                break
            end
        else
            break
        end
    end
    s = 1.0
    for dir in (-1, 1)
        j = j0 + dir
        while j >= 1 && abs(j - j0) <= 20_000
            d = logW(float(j)) - w0
            s += exp(d)
            d < -40.0 && break
            j += dir
        end
    end
    kernel = (y * μ^(1.0 - p) / (1.0 - p) - μ^(2.0 - p) / (2.0 - p)) / φ
    return kernel - log(y) + w0 + log(s)
end

@testset "Tweedie logpdf exact p = 1.5 closed form (#1177)" begin
    # Reference values quoted in issue #1177
    @test tweedie_logpdf(2.0, 2.0, 1e-7, 1.5) ≈ 6.620248900225402 atol = 1e-9
    @test tweedie_logpdf(8.0, 8.0, 1e-6, 1.5) ≈ 4.429235556371956 atol = 1e-9

    for y in (0.5, 2.0, 8.0), φ in (1e-3, 1e-5, 1e-6, 1e-7, 1e-8, 1e-10)
        exact = _tweedie_p15_exact_logpdf(y, y, φ)
        got = tweedie_logpdf(y, y, φ, 1.5)
        @test got ≈ exact atol = 1e-9
    end

    # Off-mode mean μ ≠ y
    for (y, μ, φ) in ((2.0, 2.001, 1e-7), (2.0, 1.9999, 1e-10), (8.0, 8.0005, 1e-8))
        exact = _tweedie_p15_exact_logpdf(y, μ, φ)
        @test tweedie_logpdf(y, μ, φ, 1.5) ≈ exact atol = 1e-9
    end

    # Huge j* > typemax(Int): must not overflow Int in round(Int, j*)
    @test tweedie_logpdf(2.0, 2.0, 1e-20, 1.5) ≈ _tweedie_p15_exact_logpdf(2.0, 2.0, 1e-20) atol = 1e-9
    @test isfinite(GLLVModels._tweedie_logA(2.0, 1e-20, 1.5))
    @test isfinite(GLLVModels._tweedie_logA_ad(2.0, 1e-20, 1.5))
end

@testset "Tweedie series-to-quadrature continuity (#1177)" begin
    y = 2.0
    for p in (1.05, 1.2, 1.5, 1.8, 1.95)
        # Dispersion placing s0 = sqrt((p - 1) * j*) exactly at 100
        j_thr = 10_000.0 / (p - 1.0)
        φ_thr = y^(2.0 - p) / ((2.0 - p) * j_thr)
        φ_lo = φ_thr * 0.999   # s0 > 100 -> quadrature
        φ_hi = φ_thr * 1.001   # s0 < 100 -> direct series

        @test GLLVModels._tweedie_use_quad(y, φ_lo, p)
        @test !GLLVModels._tweedie_use_quad(y, φ_hi, p)

        # Direct comparison at the threshold against the exact quadrature value
        v_quad = tweedie_logpdf(y, y, φ_lo, p)
        v_ser  = tweedie_logpdf(y, y, φ_hi, p)
        r_hi   = _tweedie_direct_logpdf(y, y, φ_hi, p)
        @test v_ser ≈ r_hi atol = 1e-7
        # At p = 1.05, N = 4e6 so Float64 rounding in direct series is O(1e-8)
        @test v_quad ≈ v_ser atol = 2e-3

        # Check smooth log-density difference across the switch vs quadrature at both sides
        N_lo, rem_lo = GLLVModels._tweedie_logA_quad_parts(y, φ_lo, p)
        N_hi, rem_hi = GLLVModels._tweedie_logA_quad_parts(y, φ_hi, p)
        @test rem_lo ≈ rem_hi atol = 2e-3
        @test v_quad ≈ rem_lo atol = 1e-12
        @test v_ser ≈ rem_hi atol = 1e-6

        # Smooth derivative wrt log φ across the switch (slope ≈ -0.5 for logA_rem at μ = y)
        h = 1e-4
        d_quad = (tweedie_logpdf(y, y, φ_lo * exp(h), p) - tweedie_logpdf(y, y, φ_lo * exp(-h), p)) / (2h)
        d_ser  = (tweedie_logpdf(y, y, φ_hi * exp(h), p) - tweedie_logpdf(y, y, φ_hi * exp(-h), p)) / (2h)
        @test d_quad ≈ -0.5 atol = 1e-2
        @test d_ser ≈ d_quad atol = 1e-2
    end
end

@testset "Tweedie _tweedie_logA_ad ForwardDiff gradient (#1177)" begin
    y = 2.0
    for φ in (1e-2, 1e-8), p in (1.2, 1.5, 1.85)
        f(x) = GLLVModels._tweedie_logA_ad(y, exp(x[1]), x[2])
        x0 = [log(φ), p]
        g = ForwardDiff.gradient(f, x0)
        @test all(isfinite, g)
        hφ = φ < 1e-4 ? 1e-5 : 1e-6
        hp = φ < 1e-4 ? 1e-5 : 1e-6
        fd_logφ = (f([x0[1] + hφ, x0[2]]) - f([x0[1] - hφ, x0[2]])) / (2hφ)
        fd_p    = (f([x0[1], x0[2] + hp]) - f([x0[1], x0[2] - hp])) / (2hp)
        @test g[1] ≈ fd_logφ rtol = 1e-5
        @test g[2] ≈ fd_p    rtol = 1e-5
        @test GLLVModels._tweedie_logA_ad(y, φ, p) ≈ GLLVModels._tweedie_logA(y, φ, p) rtol = 1e-13 atol = 1e-8
    end

    # Cross-check _tweedie_rank_normalizer derivative path at small φ (uses quadrature)
    rn = GLLVModels._tweedie_rank_normalizer(2.0, 1e-8, 1.5, true, true)
    @test isfinite(rn.value) && isfinite(rn.logphi) && isfinite(rn.power)
    @test rn.value ≈ _tweedie_p15_exact_logA(2.0, 1e-8) rtol = 1e-13
    g_ad = ForwardDiff.gradient(x -> GLLVModels._tweedie_logA_ad(2.0, exp(x[1]), x[2]), [log(1e-8), 1.5])
    @test rn.logphi ≈ g_ad[1] rtol = 1e-10
    @test rn.power  ≈ g_ad[2] rtol = 1e-10

    # Quadrature path stays allocation-free for Float64
    _alloc_check_1177() = GLLVModels._tweedie_logA(2.0, 1e-8, 1.5)
    _alloc_check_1177()
    if VERSION >= v"1.11"
        @test (@allocated _alloc_check_1177()) == 0
    end
end

@testset "Tweedie logpdf derivative in μ at small dispersion (#1177)" begin
    # The quadrature branch must accept a dual μ, as the direct series does.
    for φ in (1e-2, 1e-7)
        d = ForwardDiff.derivative(m -> tweedie_logpdf(2.0, m, φ, 1.5), 2.001)
        @test d ≈ (2.0 - 2.001) * 2.001^(-1.5) / φ rtol = 1e-8
    end
end
