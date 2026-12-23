# A zero observation weight drops the cell exactly like `mask` (docs of `fit_gllvm`). The Poisson
# Laplace fitter used to keep zero-weight cells in its observation mask: a trait whose weights
# were all zero kept its start values and the fit reported converged = true, and a NaN or other
# non-count value at a zero-weight cell threw a raw InexactError (the same value at a masked
# cell is accepted).
using Test
using GLLVModels
using Distributions: Poisson
using Random

@testset "Poisson weights: a zero-weight cell is an unobserved cell" begin
    rng = Xoshiro(21)
    p, n, K = 4, 40, 1
    lam = [0.6, -0.4, 0.5, 0.3]; mu = [0.8, 0.4, 0.6, 1.0]
    z = randn(rng, n)
    Y = [rand(rng, Poisson(exp(mu[t] + lam[t] * z[s]))) for t in 1:p, s in 1:n]

    @testset "a trait with no positive weight is refused" begin
        W = ones(p, n); W[2, :] .= 0
        err = try
            fit_gllvm(Y; family = Poisson(), K = K, weights = W)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("trait 2", sprint(showerror, err))
        @test occursin("weight", sprint(showerror, err))
        @test_throws ArgumentError fit_poisson_gllvm(Y; K = K, weights = W)
        # one trait per unit weight vector cannot zero a trait unless it zeroes every cell
        @test_throws ArgumentError fit_gllvm(Y; family = Poisson(), K = K, weights = reshape([1.0, 0.0, 1.0, 1.0], p, 1))
        # zero weights only where the mask already drops the cells: the trait is still refused
        # by the existing mask check, and a trait left with one weighted cell is still fitted
        W1 = ones(p, n); W1[2, 2:end] .= 0
        f1 = fit_gllvm(Y; family = Poisson(), K = K, weights = W1)
        @test all(isfinite, f1.β) && isfinite(f1.loglik)
    end

    @testset "zero-weight cells: the fit is the masked fit" begin
        W = ones(p, n); M = trues(p, n)
        for (t, s) in ((1, 3), (4, 20), (2, 7), (3, 7), (2, 31))
            W[t, s] = 0; M[t, s] = false
        end
        fm = fit_gllvm(Y; family = Poisson(), K = K, mask = M)
        fz = fit_gllvm(Y; family = Poisson(), K = K, weights = W)
        @test fz.converged
        @test isapprox(fz.loglik, fm.loglik; atol = 1e-6)
        @test isapprox(fz.β, fm.β; atol = 1e-4)
        # the value at a zero-weight cell is never read: NaN, a negative, a non-integer or a
        # huge count there gives the same fit, as it does at a masked cell
        for bad in (NaN, -3.0, 0.5, 1.0e6, Inf)
            Yb = Float64.(Y); Yb[.!M] .= bad
            fb = fit_gllvm(Yb; family = Poisson(), K = K, weights = W)
            @test fb.loglik == fz.loglik
            @test fb.β == fz.β
            @test fb.Λ == fz.Λ
        end
        # a non-count value at a cell with a positive weight is still refused
        Yb = Float64.(Y); Yb[1, 1] = 0.5
        @test_throws ArgumentError fit_gllvm(Yb; family = Poisson(), K = K, weights = W)
    end

    @testset "weights without a zero are unchanged" begin
        Wc = 0.5 .+ rand(Xoshiro(3), p, n)
        fw = fit_gllvm(Y; family = Poisson(), K = K, weights = Wc)
        @test fw.converged
        @test isapprox(GLLVModels.poisson_marginal_loglik_laplace(Y, fw.Λ, fw.β; weights = Wc),
                       fw.loglik; atol = 1e-6)
    end
end
