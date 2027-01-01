# refs #1501: 1×1 fit_gllvm(Normal()) must not AssertionError in LineSearches.
using Test, GLLVModels, Distributions

@testset "issue 1501: single-cell fit_gllvm(Normal()) guard" begin
    Y = reshape([1.0], 1, 1)
    fgg = fit_gaussian_gllvm(Y; K = 1)
    @test isfinite(fgg.logLik) && fgg.converged
    err = try
        fit_gllvm(Y; family = Normal(), K = 1)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("fit_gaussian_gllvm", sprint(showerror, err))
    # The `X` route gave the same raw AssertionError; it now gives the same message.
    for X in (ones(1, 1, 1), fill(2.0, 1, 1, 2))
        errX = try
            fit_gllvm(Y; family = Normal(), K = 1, X = X)
            nothing
        catch e
            e
        end
        @test errX isa ArgumentError
        @test occursin("at least two sites", sprint(showerror, errX))
    end
    # With two sites the X route still fits.
    f2 = fit_gllvm(reshape([1.0, 2.0], 1, 2); family = Normal(), K = 1, X = ones(1, 2, 1))
    @test isfinite(f2.logLik)
end