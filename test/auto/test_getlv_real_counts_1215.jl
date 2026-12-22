using GLLVModels, Test, Random
import Distributions

# `getLV` / `predict` / `residuals` on the NB2 and NB1 fits took only an integer-typed `Y`,
# so a Float64 or Float32 matrix of whole numbers was a raw MethodError. They now take any
# real matrix: whole-valued decimals give exactly the scores of the Int matrix, and a value at
# an observed cell that is not a finite whole number >= 0 is an ArgumentError naming the cell.
@testset "NB2 / NB1 getLV accept whole-valued real Y and refuse other values" begin
    rng = MersenneTwister(20261215)
    p, n = 4, 40
    Λ = reshape([0.8, -0.5, 0.4, 0.3], p, 1)
    β = [1.5, 0.5, 1.5, 0.2]
    μ = exp.(β .+ Λ * randn(rng, n)')
    Y = [rand(rng, Distributions.NegativeBinomial(3.0, 3.0 / (3.0 + μ[t, i]))) for t in 1:p, i in 1:n]
    kw = (K = 1, iterations = 30)
    fits = (("NB2 grouped", fit_nb_gllvm_grouped(Y; kw..., group = [1, 1, 2, 2])),
            ("NB1 grouped", GLLVModels.fit_nb1_gllvm_grouped(Y; kw..., group = [1, 1, 2, 2])),
            ("NBFit", fit_nb_gllvm(Y; K = 1)),
            ("NB1Fit", GLLVModels.fit_nb1_gllvm(Y; K = 1)))
    for (name, fit) in fits
        @testset "$name" begin
            Z = getLV(fit, Y)
            @test size(Z) == (n, 1) && all(isfinite, Z)
            @test getLV(fit, Float64.(Y)) == Z
            @test getLV(fit, Float32.(Y)) == Z
            @test predict(fit, Float32.(Y)) == predict(fit, Y)
            # (there is no residuals method for the NB1 grouped fit)
            name == "NB1 grouped" || @test residuals(fit, Float64.(Y); rng = MersenneTwister(1)) ==
                residuals(fit, Y; rng = MersenneTwister(1))
            for bad in (2.5, -1.0, NaN, Inf)
                Yb = Float64.(Y); Yb[2, 3] = bad
                err = try getLV(fit, Yb) catch e e end
                @test err isa ArgumentError
                err isa ArgumentError && @test occursin("getLV: Y[2, 3]", err.msg)
            end
            # an unobserved cell is not checked (the NB1 mode search still converts every cell
            # to Int before masking, so a masked 2.5 is only tested for NB2)
            m = trues(p, n); m[2, 3] = false
            Yb = Float64.(Y); Yb[2, 3] = startswith(name, "NB1") ? 7.0 : 2.5
            @test getLV(fit, Yb; mask = m) == getLV(fit, Y; mask = m)
        end
    end
end
