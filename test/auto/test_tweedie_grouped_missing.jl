using GLLVModels, Test, Random
import Distributions

# `fit_tweedie_gllvm_grouped(Y::AbstractMatrix{<:Real}; ...)` refused a `Y` holding `missing`
# with a raw MethodError, although its body replaces `missing` and derives the mask from it,
# as the other eight grouped fitters do. The signature now takes any `AbstractMatrix`.
@testset "fit_tweedie_gllvm_grouped accepts missing in Y" begin
    rng = MersenneTwister(20261215)
    p, n = 4, 40
    Λ = reshape([0.8, -0.5, 0.4, 0.3], p, 1)
    β = [1.5, 0.5, 1.5, 0.2]
    μ = exp.(β .+ Λ * randn(rng, n)')
    Y = [rand(rng) < 0.25 ? 0.0 : rand(rng, Distributions.Gamma(2.0, μ[t, i] / 2.0)) for t in 1:p, i in 1:n]
    M = trues(p, n); M[1, 2] = false; M[3, 7] = false; M[4, 20:22] .= false
    Ym = Matrix{Union{Missing, Float64}}(Y); Ym[.!M] .= missing
    g = [1, 1, 2, 2]
    fitter = GLLVModels.fit_tweedie_gllvm_grouped
    for (name, kw) in (("shared power", (;)), ("fixed power", (power = 1.4,)),
                       ("per-trait power", (power_group = :species,)))
        @testset "$name" begin
            fm = try
                fitter(Ym; K = 1, group = g, kw...)
            catch e
                e
            end
            @test !(fm isa Exception)
            fm isa Exception && continue
            fk = fitter(Y; K = 1, group = g, mask = M, kw...)
            @test isfinite(fm.loglik)
            @test fm.loglik ≈ fk.loglik atol = 1e-8
            @test fm.β ≈ fk.β atol = 1e-8
            @test fm.φ ≈ fk.φ rtol = 1e-8
            @test fm.converged == fk.converged
            # `missing` together with a matching explicit mask is the same fit
            fb = fitter(Ym; K = 1, group = g, mask = M, kw...)
            @test fb.loglik ≈ fk.loglik atol = 1e-8
        end
    end
    # a matrix typed to allow `missing` but holding none is the complete-data fit
    Yu = Matrix{Union{Missing, Float64}}(Y)
    f0 = fitter(Y; K = 1, group = g)
    fu = try
        fitter(Yu; K = 1, group = g)
    catch e
        e
    end
    @test !(fu isa Exception)
    fu isa Exception || @test fu.loglik == f0.loglik
    # the front door reaches the same fitter
    ff = try
        fit_gllvm(Ym; family = GLLVModels.TweedieED(1.0, 1.5), K = 1, disp_group = :species)
    catch e
        e
    end
    @test !(ff isa MethodError)
end
