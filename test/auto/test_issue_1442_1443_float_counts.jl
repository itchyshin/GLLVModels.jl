# Issues #1442 (Poisson) and #1443 (NB2): post-fit accepts integral Float64 counts.
using Test, GLLVModels, Distributions, Random

@testset "Poisson post-fit accepts integral Float64 counts (#1442)" begin
    Random.seed!(1442)
    Y_int = rand(0:4, 8, 10)
    Y = float.(Y_int)
    fit = fit_gllvm(Y; family = Poisson(), K = 2, iterations = 80)
    @test predict(fit, Y) ≈ predict(fit, Y_int)
    @test fitted(fit, Y) ≈ fitted(fit, Y_int)
    @test size(residuals(fit, Y)) == size(Y)
    @test residuals(fit, Y; rng = Random.Xoshiro(1)) ≈
          residuals(fit, Y_int; rng = Random.Xoshiro(1))
    Ybad = copy(Y)
    Ybad[2, 3] = 1.5
    @test_throws ArgumentError predict(fit, Ybad)
end

@testset "NB2 post-fit accepts integral Float64 counts (#1443)" begin
    Random.seed!(17)
    Y_int = rand(0:8, 8, 10)
    Y = float.(Y_int)
    fit = fit_gllvm(Y; family = NegativeBinomial(), K = 2, iterations = 80)
    @test predict(fit, Y) ≈ predict(fit, Int.(Y))
    @test size(getLV(fit, Y)) == (size(Y, 2), 2)
    @test getLV(fit, Y) ≈ getLV(fit, Y_int)
    @test residuals(fit, Y; rng = Random.Xoshiro(1)) ≈
          residuals(fit, Y_int; rng = Random.Xoshiro(1))
    @test residuals(fit, Y; type = :pearson) ≈ residuals(fit, Y_int; type = :pearson)
    Ybad = copy(Y)
    Ybad[1, 1] = 2.2
    @test_throws ArgumentError predict(fit, Ybad)
end

# 1e20 is a whole number but does not fit in Int: `Int(y)` used to stop with a raw InexactError.
@testset "Post-fit names a whole number too large for Int (#1442, #1443)" begin
    Random.seed!(1442)
    Y_int = rand(0:4, 6, 20)
    for family in (Poisson(), NegativeBinomial())
        fit = fit_gllvm(Y_int; family = family, K = 1, iterations = 80)
        for big in (1e20, 2.0^63)          # 2.0^63 is the first Float64 above typemax(Int)
            Y = float.(Y_int); Y[2, 3] = big
            for f in (getLV, predict, fitted, residuals)
                err = try f(fit, Y); nothing catch e; e end
                @test err isa ArgumentError
                @test occursin("Y[2, 3]", sprint(showerror, err))
                @test occursin("too large", sprint(showerror, err))
            end
        end
        # An unobserved cell may hold anything of this size: it is never read.
        M = trues(size(Y_int)); M[2, 3] = false
        Y = float.(Y_int); Y[2, 3] = 1e20
        @test getLV(fit, Y; mask = M) ≈ getLV(fit, Y_int; mask = M)
        # Observed, with a mask on another cell.
        M2 = trues(size(Y_int)); M2[1, 1] = false
        @test_throws ArgumentError getLV(fit, Y; mask = M2)
    end
end
