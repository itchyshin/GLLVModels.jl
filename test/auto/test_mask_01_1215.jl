using GLLVModels, Test, Distributions, StableRNGs

# A 0/1 observation `mask` (Int or Float64) is accepted and read as Bool (1 = observed): the fit
# is identical to the one for the Bool mask. Any other mask is an ArgumentError naming `mask`.
# On main every 0/1 case stopped with `TypeError: non-boolean (Int64) used in boolean context`.

@testset "a 0/1 observation mask is read as Bool" begin
    rng = StableRNG(20261215)
    p, n = 4, 14
    Yc = rand(rng, Poisson(3.0), p, n)
    Yb = rand(rng, 0:1, p, n)
    Yg = rand(rng, Gamma(2.0, 1.0), p, n)
    Yn = rand(rng, NegativeBinomial(4, 0.5), p, n)
    Yo = rand(rng, 1:3, p, n); Yo[:, 1:3] .= [1, 2, 3, 1]
    Yr = randn(rng, p, n)
    M = trues(p, n); M[2, 3] = false; M[1, 1] = false; M[4, 7] = false

    ll(f) = f.loglik
    cases = [
        "Gaussian"      => m -> fit_gaussian_gllvm(Yr; K = 1, mask = m).logLik,
        "fit_gllvm"     => m -> fit_gllvm(Yc; K = 1, family = Poisson(), mask = m).loglik,
        "Poisson Laplace" => m -> fit_poisson_gllvm(Yc; K = 1, mask = m).loglik,
        "Poisson VA"    => m -> fit_poisson_gllvm_va(Yc; K = 1, mask = m).loglik,
        "NB2"           => m -> fit_nb_gllvm(Yn; K = 1, mask = m).loglik,
        "Binomial"      => m -> fit_binomial_gllvm(Yb; K = 1, mask = m).loglik,
        "Gamma"         => m -> fit_gamma_gllvm(Yg; K = 1, mask = m).loglik,
        "Ordinal"       => m -> fit_ordinal_gllvm(Yo; K = 1, mask = m).loglik,
    ]
    @testset "$name" for (name, f) in cases
        ref = f(M)
        @test isfinite(ref)
        @test abs(f(Int.(M)) - ref) <= 1e-10
        @test abs(f(Float64.(M)) - ref) <= 1e-10
    end

    @testset "other values are refused, naming mask" begin
        bad = [2 .* Int.(M), let m = Float64.(M); m[2, 3] = 0.5; m end,
               let m = Float64.(M); m[1, 2] = NaN; m end,
               let m = Matrix{Union{Missing,Int}}(Int.(M)); m[3, 2] = missing; m end]
        for (name, f) in cases, m in bad
            err = try f(m); nothing catch e; e end
            @test err isa ArgumentError
            err isa ArgumentError && @test occursin("`mask`", sprint(showerror, err))
        end
        err = try fit_poisson_gllvm(Yc; K = 1, mask = 2 .* Int.(M)); nothing catch e; e end
        @test occursin("(2, 1)", sprint(showerror, err))
        # a non-matrix
        err = try fit_poisson_gllvm(Yc; K = 1, mask = vec(M)); nothing catch e; e end
        @test err isa ArgumentError && occursin("`mask`", sprint(showerror, err))
    end

    @testset "post-fit methods on a Poisson fit" begin
        fit = fit_poisson_gllvm(Yc; K = 1, mask = M)
        Mi = Int.(M); Mf = Float64.(M)
        @test getLV(fit, Yc; mask = Mi) == getLV(fit, Yc; mask = M)
        @test getLV(fit, Yc; mask = Mf) == getLV(fit, Yc; mask = M)
        @test predict(fit, Yc; mask = Mi) == predict(fit, Yc; mask = M)
        @test residuals(fit, Yc; mask = Mi, rng = StableRNG(1)) == residuals(fit, Yc; mask = M, rng = StableRNG(1))
        @test nobs(fit, Yc; mask = Mi) == count(M)
        @test bic(fit, Yc; mask = Mf) == bic(fit, Yc; mask = M)
        @test link_residual(fit, Yc; mask = Mi) == link_residual(fit, Yc; mask = M)
        @test_throws ArgumentError nobs(fit, Yc; mask = 2 .* Mi)
        @test_throws ArgumentError getLV(fit, Yc; mask = 2 .* Mi)
    end
end
