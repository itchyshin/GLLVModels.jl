using GLLVModels, Test, Random, QuadGK, Distributions

# Direct coverage of `tweedie_cdf` (src/families/tweedie.jl): the exact atom at 0 plus the
# positive-part mass from the compound Poisson-Gamma series. Part of #767.
#
# `BROKEN_*` mark cases whose measured error exceeds the tolerance asserted for the case;
# each is `@test_broken`, so a fix in src/ turns it into an "Unexpected Pass" and forces
# the marker to be dropped. All are empty now: the markers recorded the defects of the
# former 200-point Simpson rule (a non-monotone upper tail for (1,1,1.5) and (0.2,0.5,1.2),
# F = 1 for every y > 0 at (5,2,1.8), and the mean and Monte Carlo checks that followed
# from those), and the series removes them.

# Independent reference: atom + adaptive Gauss-Kronrod of the positive density.
_ref_cdf(y, μ, φ, p) = exp(tweedie_logpdf(0.0, μ, φ, p)) +
    first(quadgk(t -> exp(tweedie_logpdf(t, μ, φ, p)), 0.0, y; rtol = 1e-12, atol = 0.0))

# Tweedie draw (compound Poisson-Gamma), same construction as the bootstrap sampler.
_draw(rng, μ, φ, p) = GLLVModels._rand_tweedie(rng, μ, φ, p)

# Broken-aware assertion: `broken` cases record `@test_broken`, the rest `@test`.
function _check(ok::Bool, broken::Bool)
    if broken
        @test_broken ok
    else
        @test ok
    end
end

const BROKEN_MONO = Set{Tuple}()
const BROKEN_TAIL = Set{Tuple}()
const BROKEN_REF = Set{Tuple}()
const BROKEN_MEAN = Set{Tuple}()
const BROKEN_MC = Set{Tuple}()

# Second independent reference, with no Tweedie density at all: the compound Poisson-Gamma
# mixture summed directly over every N up to far beyond the Poisson mass.
function _ref_cdf_mixture(y, μ, φ, p)
    λ = μ^(2 - p) / (φ * (2 - p)); a = (2 - p) / (p - 1); γ = φ * (p - 1) * μ^(p - 1)
    s = exp(-λ)
    for N in 1:(ceil(Int, λ + 40 * sqrt(λ)) + 200)
        s += pdf(Poisson(λ), N) * cdf(Gamma(N * a, γ), y)
    end
    return s
end

@testset "tweedie_cdf" begin
    cases = [(1.0, 1.0, 1.5), (0.2, 0.5, 1.2), (5.0, 2.0, 1.8)]

    @testset "y = 0 is the exact atom" begin
        for (μ, φ, p) in [cases; (3.0, 0.5, 1.3); (0.7, 2.0, 1.7)]
            @test tweedie_cdf(0.0, μ, φ, p) ≈ exp(-μ^(2 - p) / (φ * (2 - p))) rtol = 1e-12
        end
    end

    @testset "y < 0 pins current behaviour" begin
        # Documented, not ruled on: the CDF of a nonnegative variable is 0 below 0, but the
        # implementation returns the atom F0 = P(Y = 0) for every y <= 0.
        for (μ, φ, p) in cases
            F0 = exp(-μ^(2 - p) / (φ * (2 - p)))
            @test tweedie_cdf(-1.0, μ, φ, p) == tweedie_cdf(0.0, μ, φ, p)
            @test tweedie_cdf(-1e-9, μ, φ, p) ≈ F0 rtol = 1e-12
        end
    end

    @testset "monotone non-decreasing, within [0,1], upper tail" begin
        for (μ, φ, p) in cases
            grid = vcat(0.0, 10.0 .^ range(-6, log10(40 * μ^p * φ + 40 * μ), length = 200))
            F = [tweedie_cdf(y, μ, φ, p) for y in grid]
            @test all(0.0 .<= F .<= 1.0)
            _check(all(diff(F) .>= -1e-12), (μ, φ, p) in BROKEN_MONO)
            _check(tweedie_cdf(grid[end], μ, φ, p) > 1 - 1e-3, (μ, φ, p) in BROKEN_TAIL)
        end
    end

    @testset "agrees with quadrature reference (1e-6)" begin
        for (μ, φ, p) in cases
            for y in (1e-6, 1e-3, 0.1, 0.5 * μ, μ, 2μ, 5μ)
                err = abs(tweedie_cdf(y, μ, φ, p) - _ref_cdf(y, μ, φ, p))
                _check(err < 1e-6, (μ, φ, p) in BROKEN_REF)
            end
        end
    end

    @testset "tiny dispersion and tiny y" begin
        for (μ, φ, p) in [(1.0, 0.05, 1.5), (1.0, 0.01, 1.3)], y in (1e-6, 1e-3, 0.1, 0.5, 1.0, 2.0)
            err = abs(tweedie_cdf(y, μ, φ, p) - _ref_cdf(y, μ, φ, p))
            _check(err < 1e-6, false)
        end
    end

    @testset "integral of 1 - F recovers the mean (1e-3)" begin
        for (μ, φ, p) in cases
            ymax = 60 * μ^p * φ / μ + 60 * μ
            I = first(quadgk(y -> 1 - tweedie_cdf(y, μ, φ, p), 0.0, ymax; rtol = 1e-8))
            _check(abs(I - μ) < 1e-3, (μ, φ, p) in BROKEN_MEAN)
        end
    end

    @testset "empirical CDF of simulated draws" begin
        rng = MersenneTwister(20261019)
        N = 20_000
        for (μ, φ, p) in cases
            x = [_draw(rng, μ, φ, p) for _ in 1:N]
            for q in (0.0, 0.25 * μ, μ, 2μ, 4μ)
                emp = count(<=(q), x) / N
                F = tweedie_cdf(q, μ, φ, p)
                # 5 sd of a binomial proportion
                tol = 5 * sqrt(max(emp * (1 - emp), 1 / N) / N)
                _check(abs(emp - F) < tol, (μ, φ, p) in BROKEN_MC && q > 0)
            end
        end
    end

    # Regression: each case below was wrong under the 200-point Simpson rule (value on
    # main in the comment). The reference is the direct mixture sum, which never
    # evaluates the Tweedie density.
    @testset "narrow or unbounded density against the mixture reference" begin
        for (y, μ, φ, p) in [(1000.0, 1.0, 0.1, 1.5),    # main: 1.376e-6, exact 1 - 3e-15
                             (300.0, 3.0, 0.05, 1.2),    # main: 0.9315,   exact 1
                             (20.0, 0.05, 0.5, 1.3),     # main: 0.99876,  exact 1
                             (0.02, 3.0, 1.0, 1.6),      # main: 0.0929,   exact 0.02715
                             (1.0, 5.0, 2.0, 1.8),       # main: 1.0,      exact 0.296
                             (5.0, 2.0, 0.5, 1.5),       # main: correct to 3e-9
                             (2.5e3, 2.0e3, 0.3, 1.4)]   # large Poisson rate (λ about 531)
            @test tweedie_cdf(y, μ, φ, p) ≈ _ref_cdf_mixture(y, μ, φ, p) atol = 1e-12
        end
        @test tweedie_cdf(0.02, 3.0, 1.0, 1.6) ≈ 0.027150248008848958 atol = 1e-12
        @test tweedie_cdf(1000.0, 1.0, 0.1, 1.5) > 1 - 1e-12
        # far lower tail: no mass, and no NaN
        @test 0.0 <= tweedie_cdf(1e-300, 2.0e3, 0.3, 1.4) <= 1e-200
        @test tweedie_cdf(Inf, 1.0, 1.0, 1.5) ≈ 1.0 atol = 1e-12
    end

end
