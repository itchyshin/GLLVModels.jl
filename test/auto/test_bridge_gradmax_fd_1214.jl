# `bridge_fit` reported `gradient_max = 0.0` (exactly) for NB1, beta-binomial, ZIP, ZINB
# and ZIB, with and without X. Their rebuilt objective is not ForwardDiff-safe and
# returns the constant 1e12 for a Dual argument, so ForwardDiff differentiated a
# constant. The payload must carry the gradient of the objective the fit minimised.

using Test
using GLLVModels
using Random
using Distributions

function _gm1214_data(seed)
    rng = Random.MersenneTwister(seed)
    p, n = 3, 50
    z = randn(rng, n); x = randn(rng, n)
    eta = [0.8, 0.3, 1.1] .+ [0.6, -0.4, 0.5] .* z' .+ 0.3 .* x'
    Yc = [rand(rng, NegativeBinomial(3.0, 3.0 / (3.0 + exp(eta[t, s])))) for t in 1:p, s in 1:n]
    Yz = [rand(rng) < 0.25 ? 0 : Yc[t, s] for t in 1:p, s in 1:n]
    Yb = [(m = 1 / (1 + exp(-(eta[t, s] - 1)));
           rand(rng, Binomial(6, rand(rng, Beta(4m, 4 * (1 - m)))))) for t in 1:p, s in 1:n]
    Yzb = [rand(rng) < 0.25 ? 0 : Yb[t, s] for t in 1:p, s in 1:n]
    X = reshape(repeat(x', p), p, n, 1)
    return (; Yc, Yz, Yb, Yzb, X)
end

# Independent central-difference gradient of the same rebuilt objective, with a step
# different from the one the bridge uses.
function _gm1214_reference(nll, θ)
    g = similar(θ)
    for j in eachindex(θ)
        h = 1e-4 * max(1.0, abs(θ[j]))
        up = copy(θ); up[j] += h
        dn = copy(θ); dn[j] -= h
        g[j] = (nll(up) - nll(dn)) / (2h)
    end
    return maximum(abs, g)
end

@testset "bridge gradient_max is the objective's gradient, not a constant's (1214)" begin
    @testset "_bridge_objective_gradient" begin
        smooth = θ -> sum(abs2, θ) + θ[1] * θ[2]
        @test GLLVModels._bridge_objective_gradient(smooth, [1.0, 2.0]) ≈ [4.0, 5.0]
        # Not Dual-safe, and silent about it: the shape of the adapters named above.
        guarded = θ -> try
            Float64(θ[1])^2 + 3 * Float64(θ[2])
        catch
            1e12
        end
        @test GLLVModels.ForwardDiff.gradient(guarded, [1.5, 2.0]) == [0.0, 0.0]
        @test GLLVModels._bridge_objective_gradient(guarded, [1.5, 2.0]) ≈ [3.0, 3.0] rtol = 1e-7
        # An objective that fails at θ has no gradient to report.
        @test all(isnan, GLLVModels._bridge_objective_gradient(θ -> 1e12, [1.0, 2.0]))
    end

    d = _gm1214_data(1214)
    N = fill(6, 3, 50)
    cases = (
        ("nb1", d.Yc, nothing, false),
        ("nb1", d.Yc, nothing, true),
        ("betabinomial", d.Yb, 6, false),
        ("betabinomial", d.Yb, 6, true),
        ("zip", d.Yz, nothing, false),
        ("zip", d.Yz, nothing, true),
        ("zinb", d.Yz, nothing, false),
        ("zib", d.Yzb, 6, false),
    )
    for (family, Y, trials, with_x) in cases
        @testset "$(family)$(with_x ? " + X" : "")" begin
            br = with_x ? bridge_fit(; y = Y, family = family, d = 1, N = trials, X = d.X) :
                 bridge_fit(; y = Y, family = family, d = 1, N = trials)
            @test isfinite(br.gradient_max)
            @test br.gradient_max > 0
            @test br.gradient_max <= 1e-3
        end
    end

    @testset "matches an independent finite-difference gradient" begin
        Yb = d.Yb
        fit = GLLVModels.fit_beta_binomial_gllvm_grouped(Yb; K = 1, N = N, group = collect(1:3))
        ci = GLLVModels._family_ci(fit, Yb; N = N)
        reference = _gm1214_reference(ci.nll, ci.θ)
        br = bridge_fit(; y = Yb, family = "betabinomial", d = 1, N = 6)
        @test reference > 0
        @test br.gradient_max ≈ reference rtol = 0.05 atol = 1e-8
        # A point that is not a stationary point must not read as one.
        θ = ci.θ .+ 0.2
        g = GLLVModels._bridge_objective_gradient(ci.nll, θ)
        @test maximum(abs, g) ≈ _gm1214_reference(ci.nll, θ) rtol = 1e-4
        @test maximum(abs, g) > 0.1
    end
end
