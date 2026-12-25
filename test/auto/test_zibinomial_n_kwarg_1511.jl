using Test
using GLLVModels

# Issue #1511: `fit_gllvm(Y; family = ZiBinomial(), K = ..., N = ...)` forwarded an
# unsupported `N` keyword to `fit_zi_gllvm`, which only accepted `trials`.
# `fit_zi_gllvm` now accepts `N` as an alias for `trials` with the same validation.
@testset "ZiBinomial accepts N keyword alias (1511)" begin
    p, n = 3, 16
    Y = [mod(3t + 5s, 5) for t in 1:p, s in 1:n]
    Nmat = fill(4, p, n)

    ref = fit_gllvm(Y; family = ZiBinomial(), K = 1, trials = Nmat, iterations = 30)

    # Matrix and scalar whole-number N through fit_gllvm and directly via fit_zi_gllvm
    for (label, fn) in (
        ("fit_gllvm matrix N", () -> fit_gllvm(Y; family = ZiBinomial(), K = 1, N = Nmat, iterations = 30)),
        ("fit_gllvm scalar Int N", () -> fit_gllvm(Y; family = ZiBinomial(), K = 1, N = 4, iterations = 30)),
        ("fit_gllvm scalar Float64 N", () -> fit_gllvm(Y; family = ZiBinomial(), K = 1, N = 4.0, iterations = 30)),
        ("fit_gllvm N=nothing with trials", () -> fit_gllvm(Y; family = ZiBinomial(), K = 1, N = nothing, trials = Nmat, iterations = 30)),
        ("fit_gllvm trials=nothing with N", () -> fit_gllvm(Y; family = ZiBinomial(), K = 1, trials = nothing, N = Nmat, iterations = 30)),
        ("fit_zi_gllvm matrix N", () -> fit_zi_gllvm(Y; family = ZiBinomial(), K = 1, N = Nmat, iterations = 30)),
    )
        @testset "$label" begin
            f = fn()
            @test f isa ZiFit
            @test f.family === :zi_binomial
            @test f.trials == Nmat
            @test f.loglik == ref.loglik
            @test f.β == ref.β
            @test f.Λ == ref.Λ
            @test f.logit_zi == ref.logit_zi
        end
    end

    # Passing N = nothing alone still requires trial counts
    @test_throws ArgumentError fit_gllvm(Y; family = ZiBinomial(), K = 1, N = nothing)

    # Passing both N and trials is refused
    e_both = try
        fit_gllvm(Y; family = ZiBinomial(), K = 1, N = Nmat, trials = Nmat)
        nothing
    catch err
        err
    end
    @test e_both isa ArgumentError
    @test occursin("not both", e_both.msg)

    # Invalid N values are rejected with ArgumentError (same rules as trials)
    Nnan = Float64.(Nmat); Nnan[1, 1] = NaN
    Ninf = Float64.(Nmat); Ninf[1, 1] = Inf
    Nmiss = Matrix{Union{Missing, Int}}(Nmat); Nmiss[2, 2] = missing
    for (label, bad) in (
        ("length-p vector", fill(4, p)),
        ("string", "4"),
        ("non-integer scalar", 4.5),
        ("NaN scalar", NaN),
        ("Inf scalar", Inf),
        ("NaN entry", Nnan),
        ("Inf entry", Ninf),
        ("missing entry", Nmiss),
        ("non-integer entry", Nmat .+ 0.5),
        ("too small (y > N)", 2),
    )
        @testset "invalid N: $label" begin
            @test_throws ArgumentError fit_gllvm(Y; family = ZiBinomial(), K = 1, N = bad)
        end
    end

    # Single-trial data remain rejected (unidentifiable)
    e_one = try
        fit_gllvm(min.(Y, 1); family = ZiBinomial(), K = 1, N = 1)
        nothing
    catch err
        err
    end
    @test e_one isa ArgumentError
    @test occursin("single-trial", e_one.msg)

    # Wrong-shape matrix throws DimensionMismatch, matching trials
    @test_throws DimensionMismatch fit_gllvm(Y; family = ZiBinomial(), K = 1, N = Nmat[:, 1:(n - 1)])

    # Non-binomial ZI twin families refuse N with ArgumentError
    for (label, fam) in (("zi_poisson", ZiPoisson()), ("zi_nbinom2", ZiNbinom2()))
        e_fam = try
            fit_gllvm(Y; family = fam, K = 1, N = Nmat)
            nothing
        catch err
            err
        end
        @test e_fam isa ArgumentError
        @test occursin("zi_binomial", e_fam.msg)
    end
    e_direct = try
        fit_zi_gllvm(Y; family = ZiNbinom2(), K = 1, N = Nmat)
        nothing
    catch err
        err
    end
    @test e_direct isa ArgumentError
    @test occursin("zi_binomial", e_direct.msg)
end
